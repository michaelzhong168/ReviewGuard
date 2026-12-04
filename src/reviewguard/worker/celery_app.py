"""Celery/Redis transport for persisted ReviewGuard tasks."""

from collections.abc import Callable
from uuid import UUID

from celery import Celery


def create_celery(broker_url: str, process: Callable[[UUID], None]) -> Celery:
    """Pass only a task UUID over Redis. PostgreSQL owns the result."""
    app = Celery("reviewguard", broker=broker_url)
    app.conf.update(
        task_ignore_result=True,
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        task_serializer="json",
        accept_content=["json"],
        worker_prefetch_multiplier=1,
        broker_connection_timeout=5,
        broker_transport_options={"socket_timeout": 5, "socket_connect_timeout": 5},
        task_time_limit=300,
    )

    @app.task(name="reviewguard.review", shared=False)
    def review(task_id: str) -> None:
        process(UUID(task_id))

    return app
