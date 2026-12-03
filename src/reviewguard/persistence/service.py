"""PostgreSQL task state, delivery deduplication and transactional outbox."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from importlib.resources import files
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from reviewguard.schemas.review import ReviewReport
from reviewguard.schemas.service import (
    PublicationState,
    PullPreview,
    PullSnapshot,
    RepositoryScope,
    ReviewTask,
    TaskReport,
    TaskState,
)


def _task(row: dict) -> ReviewTask:
    return ReviewTask(
        id=row["id"],
        snapshot=PullSnapshot.model_validate(row["snapshot"]),
        state=row["state"],
        publication=row["publication"],
        error=row["error"],
        review_id=row["review_id"],
    )


class PostgresTasks:
    """Open short-lived connections for API calls and a session lock per worker."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(
            self._dsn,
            autocommit=True,
            row_factory=dict_row,
            connect_timeout=5,
        )

    def migrate(self) -> None:
        """Apply the bundled service schema. Run once before starting processes."""
        sql = files(__package__).joinpath("service_v1.sql").read_text()
        with self._connect() as conn, conn.transaction():
            conn.execute(sql)

    def submit(self, snapshot: PullSnapshot, delivery: UUID | None = None) -> UUID:
        """Atomically create the task, outbox and webhook receipt."""
        identity = sha256(
            f"{snapshot.installation_id}:{snapshot.repository_id}:{snapshot.pull_number}:"
            f"{snapshot.base_sha}:{snapshot.head_sha}:{snapshot.policy_version}:{snapshot.model}".encode()
        ).hexdigest()
        with self._connect() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO reviewguard_tasks "
                "(id, identity, installation_id, repository_id, snapshot) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (identity) DO NOTHING",
                (
                    uuid4(),
                    identity,
                    snapshot.installation_id,
                    snapshot.repository_id,
                    Jsonb(snapshot.model_dump(mode="json")),
                ),
            )
            task_id = conn.execute(
                "SELECT id FROM reviewguard_tasks WHERE identity = %s", (identity,)
            ).fetchone()["id"]
            if delivery is not None:
                recorded = conn.execute(
                    "INSERT INTO reviewguard_deliveries (id, task_id) VALUES (%s, %s) "
                    "ON CONFLICT (id) DO NOTHING RETURNING task_id",
                    (delivery, task_id),
                ).fetchone()
                if recorded is None:
                    original = conn.execute(
                        "SELECT task_id FROM reviewguard_deliveries WHERE id = %s",
                        (delivery,),
                    ).fetchone()["task_id"]
                    if original != task_id:
                        raise ValueError("Delivery already belongs to another snapshot")
            conn.execute(
                "INSERT INTO reviewguard_outbox (task_id) "
                "SELECT id FROM reviewguard_tasks WHERE id = %s AND state IN ('queued', 'running') "
                "ON CONFLICT DO NOTHING",
                (task_id,),
            )
            return task_id

    def delivery(self, delivery_id: UUID) -> UUID | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT task_id FROM reviewguard_deliveries WHERE id = %s",
                (delivery_id,),
            ).fetchone()
        return row["task_id"] if row else None

    def get(
        self, task_id: UUID, scope: RepositoryScope
    ) -> tuple[ReviewTask, TaskReport | None] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM reviewguard_tasks "
                "WHERE id = %s AND installation_id = %s AND repository_id = %s",
                (task_id, scope.installation_id, scope.repository_id),
            ).fetchone()
        if row is None:
            return None
        task = _task(row)
        report = (
            TaskReport(
                task=task,
                report=ReviewReport.model_validate_json(json.dumps(row["report"])),
                preview=PullPreview.model_validate(row["preview"])
                if row["preview"]
                else None,
            )
            if row["report"]
            else None
        )
        return task, report

    def cancel(self, task_id: UUID, scope: RepositoryScope) -> bool:
        """Cancel work until it completes or reserves a GitHub write."""
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                "UPDATE reviewguard_tasks SET state = 'cancelled' "
                "WHERE id = %s AND installation_id = %s AND repository_id = %s "
                "AND state IN ('queued', 'running') AND publication = 'preview' RETURNING id",
                (task_id, scope.installation_id, scope.repository_id),
            ).fetchone()
            if row:
                conn.execute(
                    "DELETE FROM reviewguard_outbox WHERE task_id = %s", (task_id,)
                )
        return row is not None

    def dispatch_one(self, send: Callable[[UUID], None]) -> bool:
        """Revisit uncompleted tasks after delivery, even if the broker lost a message."""
        with self._connect() as conn, conn.transaction():
            row = conn.execute(
                "SELECT task_id FROM reviewguard_outbox WHERE due_at <= now() "
                "ORDER BY due_at LIMIT 1 FOR UPDATE SKIP LOCKED"
            ).fetchone()
            if row is None:
                return False
            send(row["task_id"])
            conn.execute(
                "UPDATE reviewguard_outbox SET due_at = now() + interval '60 seconds' "
                "WHERE task_id = %s",
                (row["task_id"],),
            )
        return True

    @contextmanager
    def claim(self, task_id: UUID) -> Iterator["TaskRun | None"]:
        """Prevent parallel execution and release automatically on worker death."""
        with self._connect() as conn:
            locked = conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS locked",
                (str(task_id),),
            ).fetchone()["locked"]
            row = (
                conn.execute(
                    "UPDATE reviewguard_tasks SET state = 'running' "
                    "WHERE id = %s AND state IN ('queued', 'running') RETURNING *",
                    (task_id,),
                ).fetchone()
                if locked
                else None
            )
            if locked and row is None:
                conn.execute(
                    "DELETE FROM reviewguard_outbox WHERE task_id = %s", (task_id,)
                )
            yield TaskRun(conn, _task(row)) if row else None


class TaskRun:
    """Worker operations on the connection that owns the task lock."""

    def __init__(self, conn: psycopg.Connection, task: ReviewTask) -> None:
        self._conn = conn
        self.task = task

    def is_cancelled(self) -> bool:
        row = self._conn.execute(
            "SELECT state FROM reviewguard_tasks WHERE id = %s", (self.task.id,)
        ).fetchone()
        return row["state"] == TaskState.CANCELLED

    def reserve_publication(self, report: ReviewReport, preview: PullPreview) -> bool:
        """Record write intent before calling GitHub. An unknown intent can only be reconciled."""
        row = self._conn.execute(
            "UPDATE reviewguard_tasks SET publication = 'unknown', report = %s, preview = %s "
            "WHERE id = %s AND state = 'running' AND publication = 'preview' RETURNING id",
            (
                Jsonb(report.model_dump(mode="json")),
                Jsonb(preview.model_dump(mode="json")),
                self.task.id,
            ),
        ).fetchone()
        return row is not None

    def finish(
        self,
        state: TaskState,
        *,
        report: ReviewReport | None = None,
        preview: PullPreview | None = None,
        error: str | None = None,
        publication: PublicationState | None = None,
        review_id: int | None = None,
    ) -> None:
        with self._conn.transaction():
            self._conn.execute(
                "UPDATE reviewguard_tasks SET state = %s, report = COALESCE(%s, report), preview = COALESCE(%s, preview), error = %s, "
                "publication = COALESCE(%s, publication), review_id = %s "
                "WHERE id = %s AND state = 'running'",
                (
                    state.value,
                    Jsonb(report.model_dump(mode="json")) if report else None,
                    Jsonb(preview.model_dump(mode="json")) if preview else None,
                    error,
                    publication.value if publication else None,
                    review_id,
                    self.task.id,
                ),
            )
            self._conn.execute(
                "DELETE FROM reviewguard_outbox WHERE task_id = %s", (self.task.id,)
            )
