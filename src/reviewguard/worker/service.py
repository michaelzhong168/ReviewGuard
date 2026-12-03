"""Process persisted tasks through the review application and GitHub adapter."""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from reviewguard.integrations.github.service import GitHubApp, GitHubServiceError
from reviewguard.persistence.service import PostgresTasks, TaskRun
from reviewguard.schemas.review import CommitSnapshot, ReviewReport, ReviewStatus
from reviewguard.schemas.service import (
    PublicationState,
    PullPreview,
    PullSnapshot,
    RepositoryScope,
    TaskState,
)
from reviewguard.tools.git import GitError
from reviewguard.workflows.review import WorkflowError


@dataclass(frozen=True)
class ReviewWorker:
    tasks: PostgresTasks
    github: GitHubApp
    review: Callable[[TaskRun, str], ReviewReport]
    readable: frozenset[RepositoryScope]
    publishable: frozenset[RepositoryScope]

    def process(self, task_id: UUID) -> None:
        """Claim the task and run or reconcile it. Lost workers release the DB lock."""
        with self.tasks.claim(task_id) as run:
            if run is None:
                return
            snapshot = run.task.snapshot
            scope = RepositoryScope(
                installation_id=snapshot.installation_id,
                repository_id=snapshot.repository_id,
            )
            if scope not in self.readable:
                run.finish(TaskState.FAILED, error="repository_scope_revoked")
                return
            if run.task.publication == PublicationState.UNKNOWN:
                self._reconcile(run)
                return
            try:
                self._review(run, publish=scope in self.publishable)
            except GitHubServiceError as error:
                if error.code != "github_unavailable":
                    run.finish(TaskState.FAILED, error=error.code)
            except GitError as error:
                if str(error) == "github_snapshot_changed":
                    run.finish(TaskState.STALE)
                else:
                    run.finish(TaskState.FAILED, error="github_snapshot_unavailable")
            except (WorkflowError, ValueError):
                run.finish(TaskState.FAILED, error="workflow_failed")

    def _review(self, run: TaskRun, *, publish: bool) -> None:
        snapshot = run.task.snapshot
        with self.github.pull(snapshot.submission(), model=snapshot.model) as pull:
            if not pull.open or not pull.snapshot.same_version(snapshot):
                run.finish(TaskState.STALE)
                return
            report = self.review(run, pull.token)
        if run.is_cancelled():
            return
        if report.status == ReviewStatus.CANCELLED:
            run.finish(TaskState.CANCELLED, report=report)
            return
        if report.status == ReviewStatus.FAILED or (
            report.snapshot is None
            or report.snapshot.head
            != CommitSnapshot(
                kind="commit",
                commit_id=snapshot.head_sha,
            )
        ):
            run.finish(TaskState.FAILED, report=report, error="workflow_failed")
            return

        with self.github.pull(snapshot.submission(), model=snapshot.model) as pull:
            if not pull.open or not pull.snapshot.same_version(snapshot):
                run.finish(TaskState.STALE, report=report)
                return
            preview = pull.preview(report)
        if not publish:
            run.finish(TaskState.COMPLETED, report=report, preview=preview)
            return

        self._publish(run, snapshot, report, preview)

    def _publish(
        self,
        run: TaskRun,
        snapshot: PullSnapshot,
        report: ReviewReport,
        preview: PullPreview,
    ) -> None:
        try:
            with self.github.pull(
                snapshot.submission(), write=True, model=snapshot.model
            ) as pull:
                if not pull.open or not pull.snapshot.same_version(snapshot):
                    run.finish(TaskState.STALE, report=report, preview=preview)
                    return
                if not run.reserve_publication(report, preview):
                    return
                review_id = pull.publish(run.task.id, preview)
        except GitHubServiceError as error:
            if error.code in {"github_forbidden", "github_not_found"}:
                run.finish(
                    TaskState.COMPLETED,
                    report=report,
                    preview=preview,
                    publication=PublicationState.REJECTED,
                    error=error.code,
                )
            # Transport errors can occur after the remote write. Keep the intent for reconciliation.
            return
        run.finish(
            TaskState.COMPLETED,
            publication=PublicationState.PUBLISHED,
            review_id=review_id,
        )

    def _reconcile(self, run: TaskRun) -> None:
        snapshot = run.task.snapshot
        try:
            with self.github.pull(snapshot.submission(), model=snapshot.model) as pull:
                review_id = pull.find_review(
                    run.task.id, self.github.bot_login(pull.client), snapshot.head_sha
                )
                stale = not pull.open or not pull.snapshot.same_version(snapshot)
        except GitHubServiceError as error:
            if error.code in {"github_forbidden", "github_not_found"}:
                run.finish(TaskState.FAILED, error=error.code)
            return
        if review_id is not None:
            run.finish(
                TaskState.STALE if stale else TaskState.COMPLETED,
                publication=PublicationState.PUBLISHED,
                review_id=review_id,
            )
