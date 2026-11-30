"""供不同应用入口装配 Phase 00 的 Git 和模型适配器。"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from reviewguard.config.settings import ReviewConfig, load_config
from reviewguard.models.bailian import LLMResult, generate_text
from reviewguard.tools.git import GitRepository


@dataclass(frozen=True)
class ReviewResources:
    """已装配的仓库和模型配置。"""

    repository: GitRepository
    model_config: ReviewConfig

    def generate(self, *, model: str, prompt: str) -> LLMResult:
        """使用装配时加载的模型配置生成文本。"""
        return generate_text(self.model_config, model=model, prompt=prompt)


def build_review_resources(
    directory: Path, *, overrides: Mapping[str, str] | None = None
) -> ReviewResources:
    """为需要 Git 和模型的审查入口装配资源。"""
    config = load_config(overrides=overrides)
    return ReviewResources(repository=GitRepository(directory), model_config=config)
