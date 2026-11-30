"""在需要发起请求时读取并校验 ReviewGuard 配置。"""

import os
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from urllib.parse import urlsplit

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
    REVIEWGUARD_BASE_URL 在发起模型调用时必填，填写完整的 HTTPS 基础地址。
    缺少必填配置或配置值无效时抛出 ConfigError。
    """
    values = ChainMap(overrides or {}, os.environ)
    api_key = values.get("REVIEWGUARD_API_KEY", "").strip()
    if not api_key:
        raise ConfigError("REVIEWGUARD_API_KEY 必须为非空字符串")

    try:
        timeout_seconds = float(values.get("REVIEWGUARD_TIMEOUT_SECONDS", "30"))
    except ValueError:
        pass
    else:
        if isfinite(timeout_seconds) and timeout_seconds > 0:
            return ReviewConfig(
                api_key=SecretStr(api_key),
                timeout_seconds=timeout_seconds,
                base_url=_read_base_url(values.get("REVIEWGUARD_BASE_URL")),
            )

    # 转换异常可能包含原始值，仅报告规则，避免回溯输出原始值。
    raise ConfigError("REVIEWGUARD_TIMEOUT_SECONDS 必须为有限正数")


def _read_base_url(value: str | None) -> str | None:
    if value is None:
        return None

    base_url = value.strip()
    try:
        url = urlsplit(base_url)
        if (
            url.scheme == "https"
            and url.hostname
            and url.username is None
            and (url.port is None or url.port > 0)
            and "?" not in base_url
            and "#" not in base_url
            and not any(
                ord(character) <= 32 or ord(character) == 127 for character in base_url
            )
        ):
            return base_url
    except ValueError:
        pass

    raise ConfigError(
        "REVIEWGUARD_BASE_URL 必须为不含凭据、查询参数或片段的 HTTPS 地址"
    )
