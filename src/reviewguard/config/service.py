"""Deployment settings and explicit per-repository access policy."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import SecretStr

from reviewguard.schemas.service import RepositoryScope


@dataclass(frozen=True)
class RepositoryPolicy:
    scope: RepositoryScope
    api_token: SecretStr = field(repr=False)
    publish: bool = False


@dataclass(frozen=True)
class ServiceSettings:
    database_url: str = field(repr=False)
    broker_url: str = field(repr=False)
    app_id: int
    private_key: str = field(repr=False)
    webhook_secret: bytes = field(repr=False)
    model: str
    repositories: tuple[RepositoryPolicy, ...]

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        """Read process settings and reject ambiguous credentials."""
        try:
            data = json.loads(Path(os.environ["REVIEWGUARD_REPOSITORIES"]).read_text())
            policies = tuple(
                RepositoryPolicy(
                    scope=RepositoryScope(
                        installation_id=item["installation_id"],
                        repository_id=item["repository_id"],
                    ),
                    api_token=SecretStr(item["api_token"]),
                    publish=item.get("publish", False),
                )
                for item in data
            )
            settings = cls(
                database_url=os.environ["REVIEWGUARD_DATABASE_URL"],
                broker_url=os.environ["REVIEWGUARD_BROKER_URL"],
                app_id=int(os.environ["REVIEWGUARD_GITHUB_APP_ID"]),
                private_key=Path(
                    os.environ["REVIEWGUARD_GITHUB_PRIVATE_KEY_FILE"]
                ).read_text(),
                webhook_secret=os.environ["REVIEWGUARD_GITHUB_WEBHOOK_SECRET"].encode(),
                model=os.environ["REVIEWGUARD_SERVICE_MODEL"].strip(),
                repositories=policies,
            )
            tokens = {policy.api_token.get_secret_value() for policy in policies}
            if (
                not policies
                or len(tokens) != len(policies)
                or len({policy.scope for policy in policies}) != len(policies)
                or any(type(policy.publish) is not bool for policy in policies)
                or any(
                    len(token) < 32 or not token.isascii() or not token.isalnum()
                    for token in tokens
                )
                or not all(
                    (
                        settings.webhook_secret,
                        settings.model,
                        settings.database_url,
                        settings.broker_url,
                        settings.private_key,
                    )
                )
                or settings.app_id <= 0
                or len(settings.model) > 200
            ):
                raise ValueError
            return settings
        except (OSError, KeyError, ValueError, TypeError, AttributeError):
            raise ValueError(
                "Invalid or missing ReviewGuard service configuration"
            ) from None
