"""GitHub App authorization, fixed PR metadata, preview and review publication."""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from uuid import UUID

import httpx
from github.Auth import AppAuth
from pydantic import TypeAdapter, ValidationError

from reviewguard.integrations.github.preview import build_comment_preview
from reviewguard.reporting.render import render_markdown
from reviewguard.schemas.review import CommitSnapshot, ReviewReport
from reviewguard.schemas.service import (
    CommentPreview,
    PullPreview,
    PullSnapshot,
    RepositoryName,
    ReviewSubmission,
)
from reviewguard.tools.git_diff import _hunks


class GitHubServiceError(RuntimeError):
    """Stable external failure category without HTTP payloads."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class GitHubPull:
    snapshot: PullSnapshot
    open: bool
    token: str = field(repr=False)
    client: httpx.Client

    def _get_pages(self, resource: str, *, limit: int) -> Iterator[dict]:
        for page in range(1, limit + 1):
            data = _request(
                self.client,
                self.token,
                "GET",
                resource,
                params={"per_page": 100, "page": page},
            )
            if not isinstance(data, list) or any(
                not isinstance(item, dict) for item in data
            ):
                raise GitHubServiceError("github_invalid_response")
            yield from data
            if len(data) < 100:
                return

    @property
    def endpoint(self) -> str:
        return f"/repos/{self.snapshot.repository}/pulls/{self.snapshot.pull_number}"

    def preview(self, report: ReviewReport) -> PullPreview:
        """Require GitHub's current patch to contain each proposed line."""
        candidates = build_comment_preview(report, enabled=True)
        if report.snapshot is None or report.snapshot.head != CommitSnapshot(
            kind="commit",
            commit_id=self.snapshot.head_sha,
        ):
            candidates = ()
        anchors = {}
        if candidates:
            for file in self._get_pages(f"{self.endpoint}/files", limit=30):
                patch = file.get("patch")
                path = file.get("filename")
                if not isinstance(patch, str) or not isinstance(path, str):
                    continue
                try:
                    hunks = tuple(_hunks(patch.encode()))
                except (ValueError, IndexError):
                    continue
                for hunk in hunks:
                    for line in hunk.lines:
                        anchors[path, "LEFT", line.base_line] = path
                        anchors[path, "RIGHT", line.head_line] = path
                        if isinstance(file.get("previous_filename"), str):
                            anchors[
                                file["previous_filename"], "LEFT", line.base_line
                            ] = path
        comments = tuple(
            CommentPreview(
                path=anchors[entry.path, entry.side, entry.line],
                side=entry.side,
                line=entry.line,
                body=entry.body[:4000],
            )
            for entry in candidates
            if (entry.path, entry.side, entry.line) in anchors
        )[:20]
        body = render_markdown(report)
        # GitHub interprets model/repository Markdown as notifications and remote embeds.
        body = re.sub(r"[@<>\[\]]", lambda match: f"&#{ord(match[0])};", body)
        return PullPreview(
            commit_id=self.snapshot.head_sha,
            body=body[:48000],
            comments=tuple(
                entry.model_copy(
                    update={
                        "body": re.sub(
                            r"[@<>\[\]]",
                            lambda match: f"&#{ord(match[0])};",
                            entry.body,
                        )
                    }
                )
                for entry in comments
            ),
        )

    def find_review(self, task_id: UUID, bot_login: str, head_sha: str) -> int | None:
        marker = _marker(task_id)
        for review in self._get_pages(f"{self.endpoint}/reviews", limit=30):
            if (
                (review.get("body") or "").startswith(marker + "\n")
                and (review.get("user") or {}).get("login") == bot_login
                and review.get("commit_id") == head_sha
            ):
                return int(review["id"])
        return None

    def publish(self, task_id: UUID, preview: PullPreview) -> int:
        data = _request(
            self.client,
            self.token,
            "POST",
            f"{self.endpoint}/reviews",
            json={
                "commit_id": self.snapshot.head_sha,
                "event": "COMMENT",
                "body": f"{_marker(task_id)}\n\n{preview.body}",
                "comments": [comment.model_dump() for comment in preview.comments],
            },
        )
        try:
            return int(data["id"])
        except (KeyError, TypeError, ValueError):
            raise GitHubServiceError("github_invalid_response") from None


def _marker(task_id: UUID) -> str:
    return f"<!-- reviewguard:{task_id} -->"


class GitHubApp:
    """Issue short-lived GitHub credentials scoped to one repository and permission set."""

    def __init__(self, app_id: int, private_key: str, *, model: str) -> None:
        self._auth = AppAuth(app_id, private_key)
        self.model = model

    @contextmanager
    def pull(
        self,
        submission: ReviewSubmission,
        *,
        write: bool = False,
        model: str | None = None,
    ) -> Iterator[GitHubPull]:
        with httpx.Client(
            base_url="https://api.github.com",
            timeout=10,
            trust_env=False,
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        ) as client:
            data = _request(
                client,
                self._auth.token,
                "POST",
                f"/app/installations/{submission.installation_id}/access_tokens",
                json={
                    "repository_ids": [submission.repository_id],
                    "permissions": {
                        "contents": "read",
                        "pull_requests": "write" if write else "read",
                    },
                },
            )
            try:
                token = data["token"]
                permissions = data["permissions"]
                if permissions.get("contents") not in {"read", "write"} or (
                    permissions.get("pull_requests")
                    not in ({"write"} if write else {"read", "write"})
                ):
                    raise GitHubServiceError("github_forbidden")
            except (KeyError, TypeError, AttributeError):
                raise GitHubServiceError("github_invalid_response") from None
            repo = _request(
                client, token, "GET", f"/repositories/{submission.repository_id}"
            )
            try:
                repository = TypeAdapter(RepositoryName).validate_python(
                    repo["full_name"]
                )
                if repo["id"] != submission.repository_id:
                    raise GitHubServiceError("github_forbidden")
                data = _request(
                    client,
                    token,
                    "GET",
                    f"/repos/{repository}/pulls/{submission.pull_number}",
                )
                base = data["base"]
                if base["repo"]["id"] != submission.repository_id:
                    raise GitHubServiceError("github_forbidden")
                snapshot = PullSnapshot(
                    **submission.model_dump(),
                    repository=repository,
                    base_sha=base["sha"],
                    head_sha=data["head"]["sha"],
                    model=model or self.model,
                )
                pull = GitHubPull(snapshot, data["state"] == "open", token, client)
            except (KeyError, TypeError, AttributeError, ValidationError):
                raise GitHubServiceError("github_invalid_response") from None

            yield pull

    def bot_login(self, client: httpx.Client) -> str:
        data = _request(client, self._auth.token, "GET", "/app")
        if not isinstance(data, dict) or not isinstance(data.get("slug"), str):
            raise GitHubServiceError("github_invalid_response")
        return f"{data['slug']}[bot]"


def _request(
    client: httpx.Client,
    token: str,
    method: str,
    path: str,
    **kwargs: object,
) -> object:
    try:
        response = client.request(
            method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs
        )
    except httpx.HTTPError:
        raise GitHubServiceError("github_unavailable") from None
    if response.status_code == 404:
        raise GitHubServiceError("github_not_found")
    if response.status_code in (401, 403, 422):
        restriction = (
            response.status_code == 403
            and response.headers.get("x-ratelimit-remaining") == "0"
        )
        if not restriction:
            raise GitHubServiceError("github_forbidden")
    if not response.is_success:
        raise GitHubServiceError("github_unavailable")
    try:
        return response.json()
    except ValueError:
        raise GitHubServiceError("github_invalid_response") from None
