"""Versioned contracts shared by the review service and worker."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from reviewguard.schemas.review import ReviewReport

GitHubID = Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]
CommitID = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
RepositoryName = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9-]+/[A-Za-z0-9_.-]+$", max_length=160)
]


class ServiceContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RepositoryScope(ServiceContract):
    installation_id: GitHubID
    repository_id: GitHubID


class ReviewSubmission(RepositoryScope):
    pull_number: GitHubID


class PullSnapshot(ReviewSubmission):
    repository: RepositoryName
    base_sha: CommitID
    head_sha: CommitID
    model: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    policy_version: str = "1"

    def submission(self) -> ReviewSubmission:
        return ReviewSubmission(
            installation_id=self.installation_id,
            repository_id=self.repository_id,
            pull_number=self.pull_number,
        )

    def same_version(self, other: "PullSnapshot") -> bool:
        return (self.base_sha, self.head_sha) == (other.base_sha, other.head_sha)


class TaskState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STALE = "stale"


class PublicationState(StrEnum):
    PREVIEW = "preview"
    UNKNOWN = "unknown"
    PUBLISHED = "published"
    REJECTED = "rejected"


class ReviewTask(ServiceContract):
    id: UUID
    snapshot: PullSnapshot
    state: TaskState
    publication: PublicationState
    error: str | None = None
    review_id: int | None = None


class CommentPreview(ServiceContract):
    path: str
    side: str
    line: int
    body: str


class PullPreview(ServiceContract):
    commit_id: CommitID
    body: str
    comments: tuple[CommentPreview, ...]


class TaskReport(ServiceContract):
    task: ReviewTask
    report: ReviewReport
    preview: PullPreview | None


class WebhookReceipt(ServiceContract):
    disposition: str
    task_id: UUID | None = None
