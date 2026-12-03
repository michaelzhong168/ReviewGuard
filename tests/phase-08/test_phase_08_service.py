import hmac
import json
from contextlib import contextmanager
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from reviewguard.api.service import ServiceAPI, create_app
from reviewguard.config.service import RepositoryPolicy
from reviewguard.integrations.github.service import GitHubPull
from reviewguard.schemas.service import (
    PublicationState,
    PullSnapshot,
    RepositoryScope,
    ReviewTask,
    TaskState,
)

BASE = "a" * 40
HEAD = "b" * 40
SECRET = b"test-webhook-secret"
SCOPE = RepositoryScope(installation_id=1, repository_id=2)
POLICY = RepositoryPolicy(SCOPE, SecretStr("a" * 32))
OTHER = RepositoryPolicy(
    RepositoryScope(installation_id=4, repository_id=2), SecretStr("b" * 32)
)
SNAPSHOT = PullSnapshot(
    **SCOPE.model_dump(),
    pull_number=3,
    repository="demo/example",
    model="test",
    base_sha=BASE,
    head_sha=HEAD,
)
AUTH = {"Authorization": f"Bearer {POLICY.api_token.get_secret_value()}"}
OTHER_AUTH = {"Authorization": f"Bearer {OTHER.api_token.get_secret_value()}"}
SUBMIT = SNAPSHOT.submission().model_dump()


class Tasks:
    def __init__(self):
        self.task = None
        self.deliveries = {}
        self.submissions = 0

    def submit(self, snapshot, delivery=None):
        self.submissions += 1
        if self.task is None:
            self.task = ReviewTask(
                id=uuid4(),
                snapshot=snapshot,
                state=TaskState.QUEUED,
                publication=PublicationState.PREVIEW,
            )
        if delivery:
            self.deliveries[delivery] = self.task.id
        return self.task.id

    def delivery(self, delivery_id):
        return self.deliveries.get(delivery_id)

    def get(self, task_id, scope):
        if self.task is not None and self.task.id == task_id and scope == SCOPE:
            return self.task, None
        return None

    def cancel(self, task_id, scope):
        if self.get(task_id, scope):
            self.task = self.task.model_copy(update={"state": TaskState.CANCELLED})
            return True
        return False


class GitHub:
    def __init__(self):
        self.snapshot = SNAPSHOT
        self.calls = 0

    @contextmanager
    def pull(self, submission, **_options):
        self.calls += 1
        assert submission == SNAPSHOT.submission()
        yield GitHubPull(self.snapshot, True, "test", None)


@pytest.fixture
def service():
    tasks, github = Tasks(), GitHub()
    with TestClient(
        create_app(ServiceAPI(tasks, github, (POLICY, OTHER)), webhook_secret=SECRET)
    ) as client:
        yield client, tasks, github


def test_service_contract_auth_and_staleness(service):
    client, _, github = service
    schema = client.get("/openapi.json").json()
    assert "/v1/tasks/{task_id}/report" in schema["paths"]
    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    assert client.post("/v1/tasks", json=SUBMIT).status_code == 401
    assert client.post("/v1/tasks", json=SUBMIT, headers=OTHER_AUTH).status_code == 403
    assert (
        client.post(
            "/v1/tasks", json={**SUBMIT, "pull_number": "3"}, headers=AUTH
        ).status_code
        == 422
    )
    assert github.calls == 0
    task = client.post("/v1/tasks", json=SUBMIT, headers=AUTH)
    assert task.status_code == 202
    task_url = f"/v1/tasks/{task.json()['id']}"
    assert client.get(task_url, headers=OTHER_AUTH).status_code == 404
    assert client.get(f"{task_url}/report", headers=AUTH).status_code == 409
    github.snapshot = SNAPSHOT.model_copy(update={"head_sha": "c" * 40})
    assert client.get(task_url, headers=AUTH).json()["state"] == "stale"
    assert (
        client.post(f"{task_url}/cancel", headers=AUTH).json()["state"] == "cancelled"
    )


def test_signed_webhook_deduplication_and_invalid_input(service):
    client, tasks, github = service
    payload = {
        "action": "synchronize",
        "installation": {"id": 1},
        "repository": {"id": 2},
        "number": 3,
        "pull_request": {"base": {"sha": BASE}, "head": {"sha": HEAD}},
    }
    body = json.dumps(payload).encode()
    header = {
        "x-github-delivery": str(uuid4()),
        "x-github-event": "pull_request",
        "x-hub-signature-256": "sha256=" + hmac.digest(SECRET, body, "sha256").hex(),
    }
    path = "/v1/github/webhook"
    assert client.post(path, content=body + b" ", headers=header).status_code == 401
    assert (
        client.post(path, content=b"x" * (1024 * 1024 + 1), headers=header).status_code
        == 413
    )
    ignored = client.post(
        path, content=body, headers={**header, "x-github-event": "push"}
    )
    assert ignored.json()["disposition"] == "ignored"
    assert github.calls == 0
    accepted = client.post(path, content=body, headers=header).json()
    assert accepted["disposition"] == "accepted"
    github.snapshot = SNAPSHOT.model_copy(update={"head_sha": "c" * 40})
    duplicate = client.post(path, content=body, headers=header).json()
    assert duplicate == {"disposition": "duplicate", "task_id": accepted["task_id"]}
    stale = client.post(
        path, content=body, headers={**header, "x-github-delivery": str(uuid4())}
    )
    assert stale.json()["disposition"] == "stale"
    assert tasks.submissions == 1


@pytest.mark.parametrize(
    "status, error", [(200, None), (404, "github_not_found"), (403, "github_forbidden")]
)
def test_installation_credentials_are_scoped(monkeypatch, status, error):
    import httpx
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    from reviewguard.integrations.github.service import GitHubApp, GitHubServiceError

    private_key = rsa.generate_private_key(
        public_exponent=65537, key_size=2048
    ).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    app = GitHubApp(10, private_key.decode(), model="test")
    real_client = httpx.Client
    requests = []

    def respond(request):
        requests.append(request)
        if request.method == "POST":
            assert request.url.path == "/app/installations/1/access_tokens"
            assert request.headers["Authorization"].startswith("Bearer ey")
            assert json.loads(request.content) == {
                "repository_ids": [2],
                "permissions": {"contents": "read", "pull_requests": "write"},
            }
            return httpx.Response(
                status,
                json={
                    "token": "synthetic-short-lived-token",
                    "permissions": {"contents": "read", "pull_requests": "write"},
                },
            )
        assert request.headers["Authorization"] == "Bearer synthetic-short-lived-token"
        if request.url.path == "/repositories/2":
            return httpx.Response(200, json={"id": 2, "full_name": "demo/example"})
        assert request.url.path == "/repos/demo/example/pulls/3"
        return httpx.Response(
            200,
            json={
                "base": {"repo": {"id": 2}, "sha": BASE},
                "head": {"sha": HEAD},
                "state": "open",
            },
        )

    monkeypatch.setattr(
        "reviewguard.integrations.github.service.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs),
    )
    if error:
        with (
            pytest.raises(GitHubServiceError, match=error),
            app.pull(SNAPSHOT.submission(), write=True),
        ):
            pytest.fail("installation authorization unexpectedly succeeded")
        assert len(requests) == 1
    else:
        with app.pull(SNAPSHOT.submission(), write=True) as pull:
            assert pull.snapshot == SNAPSHOT
            assert "synthetic-short-lived-token" not in repr(pull)
        assert len(requests) == 3
