"""在需要发起请求时读取并校验 ReviewGuard 配置。"""

import os
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from pydantic import SecretStr


class ConfigError(ValueError):
    """配置缺失或无效，错误消息只包含配置项名称和约束。"""


@dataclass(frozen=True)
class ReviewConfig:
    """一次加载得到的配置，凭据的字符串表现默认脱敏。"""

    api_key: SecretStr
    timeout_seconds: float
    base_url: str | None = None


def load_config(*, overrides: Mapping[str, str] | None = None) -> ReviewConfig:
    """按显式覆盖、进程环境变量、默认值的优先级加载配置。

    REVIEWGUARD_API_KEY 去除首尾空白后必须非空。
    REVIEWGUARD_TIMEOUT_SECONDS 必须是有限正数，默认为 30 秒。
    LLM_BASE_URL 提供完整的模型服务地址。
    缺少必填配置或配置值无效时抛出 ConfigError。
    """
    values = ChainMap(overrides or {}, os.environ)
    api_key = values.get("REVIEWGUARD_API_KEY", "").strip()
    if not api_key:
        raise ConfigError("REVIEWGUARD_API_KEY 必须为非空字符串")

    base_url = values.get("LLM_BASE_URL", "")

    try:
        timeout_seconds = float(values.get("REVIEWGUARD_TIMEOUT_SECONDS", "30"))
    except ValueError:
        pass
    else:
        if isfinite(timeout_seconds) and timeout_seconds > 0:
            return ReviewConfig(
                api_key=SecretStr(api_key),
                timeout_seconds=timeout_seconds,
                base_url=base_url.strip() or None,
            )

    # 转换异常可能包含原始值，仅报告规则，避免回溯输出原始值。
    raise ConfigError("REVIEWGUARD_TIMEOUT_SECONDS 必须为有限正数")
