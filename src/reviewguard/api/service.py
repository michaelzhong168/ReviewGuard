"""Versioned task and signed GitHub webhook endpoints."""

import hmac
import json
from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from reviewguard.config.service import RepositoryPolicy
from reviewguard.integrations.github.service import GitHubApp, GitHubServiceError
from reviewguard.persistence.service import PostgresTasks
from reviewguard.schemas.service import (
    RepositoryScope,
    ReviewSubmission,
    ReviewTask,
    TaskReport,
    TaskState,
    WebhookReceipt,
)

_MAX_WEBHOOK_BYTES = 1024 * 1024
_ACTIONS = {"opened", "synchronize", "reopened", "ready_for_review"}


@dataclass(frozen=True)
class ServiceAPI:
    tasks: PostgresTasks
    github: GitHubApp
    policies: tuple[RepositoryPolicy, ...]


def create_app(service: ServiceAPI, *, webhook_secret: bytes) -> FastAPI:
    """Build the API with injectable service adapters."""
    app = FastAPI(title="ReviewGuard Agent Service", version="1.0")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        _request: Request, _error: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse({"detail": "invalid_request"}, status_code=422)

    @app.exception_handler(psycopg.Error)
    async def database_error(_request: Request, _error: psycopg.Error) -> JSONResponse:
        return JSONResponse({"detail": "storage_unavailable"}, status_code=503)

    @app.exception_handler(GitHubServiceError)
    async def github_error(
        _request: Request, error: GitHubServiceError
    ) -> JSONResponse:
        status = {"github_forbidden": 403, "github_not_found": 404}.get(error.code, 502)
        return JSONResponse({"detail": error.code}, status_code=status)

    bearer = HTTPBearer(auto_error=False)

    def authenticate(
        credential: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> RepositoryScope:
        if credential is not None and credential.credentials.isascii():
            token = credential.credentials
            for policy in service.policies:
                if hmac.compare_digest(token, policy.api_token.get_secret_value()):
                    return policy.scope
        raise HTTPException(
            401, "invalid_service_token", headers={"WWW-Authenticate": "Bearer"}
        )

    def checked_task(
        task_id: UUID, scope: RepositoryScope
    ) -> tuple[ReviewTask, TaskReport | None]:
        result = service.tasks.get(task_id, scope)
        if result is None:
            raise HTTPException(404, "task_not_found")
        task, report = result
        with service.github.pull(
            task.snapshot.submission(), model=task.snapshot.model
        ) as pull:
            if (not pull.open or not pull.snapshot.same_version(task.snapshot)) and (
                task.state not in {TaskState.CANCELLED, TaskState.FAILED}
            ):
                task = task.model_copy(update={"state": TaskState.STALE})
                if report is not None:
                    report = report.model_copy(update={"task": task})
        return task, report

    @app.post("/v1/tasks", status_code=202)
    def submit(
        request: ReviewSubmission,
        scope: Annotated[RepositoryScope, Depends(authenticate)],
    ) -> ReviewTask:
        if (request.installation_id, request.repository_id) != (
            scope.installation_id,
            scope.repository_id,
        ):
            raise HTTPException(403, "repository_scope_mismatch")
        with service.github.pull(request) as pull:
            if not pull.open:
                raise HTTPException(409, "pull_closed")
            task_id = service.tasks.submit(pull.snapshot)
        return _stored_task(task_id, scope)

    def _stored_task(task_id: UUID, scope: RepositoryScope) -> ReviewTask:
        result = service.tasks.get(task_id, scope)
        if result is None:
            raise HTTPException(404, "task_not_found")
        return result[0]

    @app.get("/v1/tasks/{task_id}")
    def get_task(
        task_id: UUID, scope: Annotated[RepositoryScope, Depends(authenticate)]
    ) -> ReviewTask:
        return checked_task(task_id, scope)[0]

    @app.get("/v1/tasks/{task_id}/report")
    def get_report(
        task_id: UUID, scope: Annotated[RepositoryScope, Depends(authenticate)]
    ) -> TaskReport:
        _, report = checked_task(task_id, scope)
        if report is None:
            raise HTTPException(409, "report_unavailable")
        return report

    @app.post("/v1/tasks/{task_id}/cancel")
    def cancel(
        task_id: UUID, scope: Annotated[RepositoryScope, Depends(authenticate)]
    ) -> ReviewTask:
        checked_task(task_id, scope)
        cancelled = service.tasks.cancel(task_id, scope)
        task = _stored_task(task_id, scope)
        if not cancelled and task.state != TaskState.CANCELLED:
            raise HTTPException(409, "task_cannot_be_cancelled")
        return task

    def accept_webhook(data: dict, delivery: UUID) -> WebhookReceipt:
        action = data.get("action")
        if not isinstance(action, str) or action not in _ACTIONS:
            return WebhookReceipt(disposition="ignored")
        try:
            pr = data["pull_request"]
            request = ReviewSubmission(
                installation_id=data["installation"]["id"],
                repository_id=data["repository"]["id"],
                pull_number=data["number"],
            )
            base_sha, head_sha = pr["base"]["sha"], pr["head"]["sha"]
        except (KeyError, TypeError, ValidationError):
            raise HTTPException(422, "invalid_pull_event") from None
        if not any(
            (p.scope.installation_id, p.scope.repository_id)
            == (request.installation_id, request.repository_id)
            for p in service.policies
        ):
            raise HTTPException(403, "repository_scope_mismatch")
        with service.github.pull(request) as pull:
            original = service.tasks.delivery(delivery)
            if original is not None:
                result = service.tasks.get(
                    original,
                    RepositoryScope(
                        installation_id=request.installation_id,
                        repository_id=request.repository_id,
                    ),
                )
                if result is None or (
                    result[0].snapshot.pull_number,
                    result[0].snapshot.base_sha,
                    result[0].snapshot.head_sha,
                ) != (request.pull_number, base_sha, head_sha):
                    raise HTTPException(409, "delivery_conflict")
                return WebhookReceipt(disposition="duplicate", task_id=original)
            if not pull.open or (base_sha, head_sha) != (
                pull.snapshot.base_sha,
                pull.snapshot.head_sha,
            ):
                return WebhookReceipt(disposition="stale")
            try:
                task_id = service.tasks.submit(pull.snapshot, delivery)
            except ValueError:
                raise HTTPException(409, "delivery_conflict") from None
        return WebhookReceipt(disposition="accepted", task_id=task_id)

    @app.post("/v1/github/webhook", status_code=202)
    async def webhook(
        request: Request,
        x_hub_signature_256: Annotated[str | None, Header()] = None,
        x_github_event: Annotated[str | None, Header()] = None,
        x_github_delivery: Annotated[str | None, Header()] = None,
    ) -> WebhookReceipt:
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > _MAX_WEBHOOK_BYTES:
                raise HTTPException(413, "delivery_too_large")
            body.extend(chunk)
        expected = "sha256=" + hmac.digest(webhook_secret, body, "sha256").hex()
        signature = x_hub_signature_256 or ""
        if not signature.isascii() or not hmac.compare_digest(expected, signature):
            raise HTTPException(401, "invalid_signature")
        try:
            delivery = UUID(x_github_delivery or "")
        except ValueError:
            raise HTTPException(422, "invalid_delivery_id") from None
        if x_github_event != "pull_request":
            return WebhookReceipt(disposition="ignored")
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(422, "invalid_pull_event") from None
        if not isinstance(data, dict):
            raise HTTPException(422, "invalid_pull_event")
        return await run_in_threadpool(accept_webhook, data, delivery)

    return app
