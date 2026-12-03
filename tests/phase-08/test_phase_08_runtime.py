import json
import os
from contextlib import contextmanager
from threading import Event
from uuid import uuid4

import httpx
import psycopg
import pytest
from celery.contrib.testing.worker import start_worker
from psycopg import sql
from psycopg.conninfo import make_conninfo

from reviewguard.integrations.github.service import GitHubPull
from reviewguard.persistence.service import PostgresTasks
from reviewguard.schemas.review import (
    CommitRange,
    CommitSnapshot,
    ReviewReport,
    ReviewRequest,
    ReviewSnapshot,
    ReviewStatus,
)
from reviewguard.schemas.service import (
    PublicationState,
    PullSnapshot,
    RepositoryScope,
    TaskState,
)
from reviewguard.worker.celery_app import create_celery
from reviewguard.worker.service import ReviewWorker

SCOPE = RepositoryScope(installation_id=12, repository_id=21)
SNAPSHOT = PullSnapshot(
    **SCOPE.model_dump(),
    pull_number=7,
    repository="example/review",
    model="test",
    base_sha="a" * 40,
    head_sha="b" * 40,
)
REPORT = ReviewReport(
    schema_version="1.0",
    run_id="review",
    status=ReviewStatus.COMPLETED,
    findings=[],
    request=ReviewRequest(
        repository_id="github:12:21",
        source=CommitRange(
            kind="commits", base=SNAPSHOT.base_sha, head=SNAPSHOT.head_sha
        ),
    ),
    snapshot=ReviewSnapshot(
        base_commit=SNAPSHOT.base_sha,
        head=CommitSnapshot(kind="commit", commit_id=SNAPSHOT.head_sha),
    ),
)


@pytest.fixture
def database():
    dsn = os.getenv("REVIEWGUARD_TEST_POSTGRES")
    if not dsn:
        pytest.skip("Set REVIEWGUARD_TEST_POSTGRES to an isolated test database")
    schema = "phase08_" + uuid4().hex
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            scoped = make_conninfo(dsn, options=f"-c search_path={schema}")
            tasks = PostgresTasks(scoped)
            tasks.migrate()
            yield tasks
        finally:
            admin.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


def test_postgres_atomic_receipt_dispatch_claim_and_cancel(database):
    task_id = database.submit(SNAPSHOT, uuid4())
    delivery = uuid4()
    assert database.submit(SNAPSHOT, delivery) == database.delivery(delivery) == task_id
    different = SNAPSHOT.model_copy(update={"head_sha": "c" * 40})
    with pytest.raises(ValueError, match="Delivery already belongs"):
        database.submit(different, delivery)

    def disconnected(_task):
        raise ConnectionError("lost broker acknowledgement")

    with pytest.raises(ConnectionError):
        database.dispatch_one(disconnected)
    seen = []
    assert database.dispatch_one(seen.append)
    assert seen == [task_id]
    assert not database.dispatch_one(seen.append)
    with database.claim(task_id) as first:
        assert first.task.id == task_id
        with database.claim(task_id) as second:
            assert second is None
        assert database.cancel(task_id, SCOPE)
        first.finish(TaskState.COMPLETED, report=REPORT)
    assert database.get(task_id, SCOPE)[0].state == TaskState.CANCELLED
    with database.claim(task_id) as recovered:
        assert recovered is None


class GitHub:
    def __init__(self, *, lose_response=False):
        self.writes = []
        self.lose_response = lose_response
        self.current = SNAPSHOT

    @contextmanager
    def pull(self, _submission, *, write=False, **_kwargs):
        def request(req):
            if req.method == "POST":
                assert write
                data = json.loads(req.content)
                self.writes.append(data)
                if self.lose_response:
                    raise httpx.ReadTimeout("response lost", request=req)
                return httpx.Response(200, json={"id": 88})
            assert req.url.path.endswith("/reviews")
            return httpx.Response(
                200,
                json=[
                    {**entry, "id": 88, "user": {"login": "app[bot]"}}
                    for entry in self.writes
                ],
            )

        with httpx.Client(
            base_url="https://api.github.com", transport=httpx.MockTransport(request)
        ) as client:
            yield GitHubPull(self.current, True, "test", client)

    def bot_login(self, _client):
        return "app[bot]"


@pytest.mark.parametrize("publish", [False, True])
def test_worker_preview_and_publication_reconciliation(database, publish):
    github = GitHub(lose_response=True)
    task = database.submit(SNAPSHOT)
    worker = ReviewWorker(
        database,
        github,
        lambda _run, _token: REPORT,
        frozenset({SCOPE}),
        frozenset({SCOPE}) if publish else frozenset(),
    )
    worker.process(task)
    saved, report = database.get(task, SCOPE)
    assert report.preview.commit_id == SNAPSHOT.head_sha
    assert saved.publication == (
        PublicationState.UNKNOWN if publish else PublicationState.PREVIEW
    )
    worker.process(task)
    worker.process(task)
    saved, _ = database.get(task, SCOPE)
    assert saved.state == TaskState.COMPLETED
    assert len(github.writes) == int(publish)
    assert saved.review_id == (88 if publish else None)


def test_worker_stops_when_pull_changes(database):
    github = GitHub()
    task = database.submit(SNAPSHOT)

    def review(_run, _token):
        github.current = SNAPSHOT.model_copy(update={"head_sha": "c" * 40})
        return REPORT

    ReviewWorker(
        database, github, review, frozenset({SCOPE}), frozenset({SCOPE})
    ).process(task)
    saved, report = database.get(task, SCOPE)
    assert saved.state == TaskState.STALE
    assert report.preview is None
    assert not github.writes


def test_real_redis_dispatch_round_trip(database):
    broker = os.getenv("REVIEWGUARD_TEST_REDIS")
    if not broker:
        pytest.skip("Set REVIEWGUARD_TEST_REDIS to an isolated Redis instance")
    complete = Event()
    github = GitHub()
    worker = ReviewWorker(
        database, github, lambda _run, _token: REPORT, frozenset({SCOPE}), frozenset()
    )

    def process(task_id):
        worker.process(task_id)
        complete.set()

    app = create_celery(broker, process)
    queue = "reviewguard-test-" + uuid4().hex
    app.conf.task_default_queue = queue
    task_id = database.submit(SNAPSHOT)
    with start_worker(app, perform_ping_check=False, shutdown_timeout=10):
        assert database.dispatch_one(
            lambda task: app.send_task("reviewguard.review", args=[str(task)])
        )
        assert complete.wait(10)
    assert database.get(task_id, SCOPE)[0].state == TaskState.COMPLETED


def test_service_restores_postgres_checkpoint_after_worker_loss(
    database,
    monkeypatch,
    repository_path,
    git_command,
):
    from pydantic import SecretStr

    from reviewguard.bootstrap import build_service
    from reviewguard.config.service import RepositoryPolicy, ServiceSettings
    from reviewguard.persistence.service import TaskRun

    base = git_command("rev-parse", "HEAD").decode().strip()
    git_command("commit", "--allow-empty", "-m", "Same tree")
    head = git_command("rev-parse", "HEAD").decode().strip()
    snapshot = SNAPSHOT.model_copy(update={"base_sha": base, "head_sha": head})
    github = GitHub()
    github.current = snapshot

    @contextmanager
    def fetch(_snapshot, _token):
        yield repository_path, base

    monkeypatch.setattr(
        "reviewguard.integrations.github.service.GitHubApp", lambda *_a, **_kw: github
    )
    monkeypatch.setattr("reviewguard.tools.github_snapshot.fetch_pull_snapshot", fetch)
    settings = ServiceSettings(
        database_url=database._dsn,
        broker_url="memory://",
        app_id=1,
        private_key="test",
        webhook_secret=b"test",
        model=snapshot.model,
        repositories=(RepositoryPolicy(SCOPE, SecretStr("a" * 32)),),
    )
    service = build_service(settings)
    service.migrate()
    task_id = database.submit(snapshot)
    finish = TaskRun.finish

    def interrupted(_run, _state, **_options):
        raise RuntimeError("simulated termination before task commit")

    with monkeypatch.context() as interruption:
        interruption.setattr(TaskRun, "finish", interrupted)
        with pytest.raises(RuntimeError, match="simulated termination"):
            service.celery.tasks["reviewguard.review"].run(str(task_id))
    assert database.get(task_id, SCOPE)[0].state == TaskState.RUNNING
    assert TaskRun.finish is finish
    restarted = build_service(settings)
    restarted.celery.tasks["reviewguard.review"].run(str(task_id))
    task, report = database.get(task_id, SCOPE)
    assert task.state == TaskState.COMPLETED
    assert report.report.status == ReviewStatus.EMPTY_DIFF
    assert report.report.snapshot.head.commit_id == head


def test_preview_maps_github_patch_sides_and_renames(monkeypatch):
    from reviewguard.integrations.github.preview import ReviewCommentPreview

    candidates = (
        ReviewCommentPreview(
            "left", SNAPSHOT.head_sha, "old.txt", "LEFT", 1, "old label"
        ),
        ReviewCommentPreview(
            "right", SNAPSHOT.head_sha, "new.txt", "RIGHT", 1, "new label"
        ),
        ReviewCommentPreview(
            "missing", SNAPSHOT.head_sha, "new.txt", "RIGHT", 30, "out of diff"
        ),
    )
    monkeypatch.setattr(
        "reviewguard.integrations.github.service.build_comment_preview",
        lambda _report, *, enabled: candidates if enabled else (),
    )

    def respond(request):
        assert request.method == "GET"
        assert request.url.path.endswith("/files")
        return httpx.Response(
            200,
            json=[
                {
                    "filename": "new.txt",
                    "previous_filename": "old.txt",
                    "patch": "@@ -1 +1 @@\n-old\n+new",
                },
                {"filename": "bad.txt", "patch": "@@ -1 +1 @@\n-old"},
            ],
        )

    with httpx.Client(
        base_url="https://api.github.com", transport=httpx.MockTransport(respond)
    ) as client:
        preview = GitHubPull(SNAPSHOT, True, "test", client).preview(REPORT)
    assert [(item.path, item.side, item.line) for item in preview.comments] == [
        ("new.txt", "LEFT", 1),
        ("new.txt", "RIGHT", 1),
    ]
