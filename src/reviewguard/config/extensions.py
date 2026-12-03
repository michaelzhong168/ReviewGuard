"""由调用方显式选择的仓库外审查扩展清单。"""

import os
import stat
import tomllib
from pathlib import Path
from typing import Annotated, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

type Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")]
type Label = Annotated[str, Field(min_length=1, max_length=240)]
type PathPatterns = Annotated[list[Label], Field(min_length=1, max_length=16)]


class ExtensionConfigError(ValueError):
    """配置无效或与运行授权不符。"""


class _Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, hide_input_in_errors=True
    )


class Source(_Config):
    """管理员批准的内容、版本及适用路径。"""

    name: Identifier
    source: Label
    version: Label
    paths: PathPatterns
    text: Annotated[str, Field(min_length=1, max_length=16_384)]


class Skill(Source):
    """可按路径和显式规则选择的专项审查指导。"""

    rules: Annotated[list[Identifier], Field(max_length=16)] = []


class Mcp(_Config):
    """单个明确获准的本机端点及固定无参数工具。"""

    endpoint: Label
    version: Label
    tools: Annotated[list[Identifier], Field(min_length=1, max_length=8)]

    @model_validator(mode="after")
    def validate_endpoint(self) -> Self:
        try:
            url = urlsplit(self.endpoint)
            port = url.port
        except ValueError:
            raise ValueError("MCP 端点格式无效") from None
        if (
            url.scheme != "http"
            or url.hostname not in {"127.0.0.1", "::1"}
            or not port
            or url.username is not None
            or url.password is not None
            or url.netloc not in {f"127.0.0.1:{port}", f"[::1]:{port}"}
            or not url.path
            or url.query
            or url.fragment
            or any(ord(char) <= 32 or ord(char) >= 127 for char in self.endpoint)
        ):
            raise ValueError("MCP 端点须为明确的本机 HTTP 地址及端口")
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("MCP 工具名称重复")
        return self


class Extensions(_Config):
    """能力声明与运行开关分离，默认全关。"""

    repository: Label
    enable_skills: bool = False
    enable_rag: bool = False
    enable_mcp: bool = False
    max_prompt_bytes: Annotated[int, Field(ge=256, le=8192)] = 4096
    rules: Annotated[list[Identifier], Field(max_length=32)] = []
    skills: Annotated[list[Skill], Field(max_length=32)] = []
    documents: Annotated[list[Source], Field(max_length=64)] = []
    mcp: Mcp | None = None

    @property
    def enabled(self) -> bool:
        return self.enable_skills or self.enable_rag or self.enable_mcp

    @model_validator(mode="after")
    def validate_capabilities(self) -> Self:
        for enabled, entries, name in (
            (self.enable_skills, self.skills, "skills"),
            (self.enable_rag, self.documents, "documents"),
            (self.enable_mcp, self.mcp, "mcp"),
        ):
            if enabled and not entries:
                raise ValueError(f"已启用的扩展缺少配置 {name}")
        for sources in (self.skills, self.documents):
            if len({source.name for source in sources}) != len(sources):
                raise ValueError("扩展来源名称重复")
            if any(
                not item.source.strip() or not item.version.strip() for item in sources
            ):
                raise ValueError("扩展来源和版本不能为空")
        return self


def load_extensions(path: Path) -> Extensions:
    """以一次有界读取加载受信清单，错误消息不显示字段值。"""
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ExtensionConfigError("扩展清单必须为普通文件")
            body = stream.read(256 * 1024 + 1)
        if len(body) > 256 * 1024:
            raise ExtensionConfigError("扩展清单超过 256 KiB")
        return Extensions.model_validate(tomllib.loads(body.decode()))
    except ValidationError as error:
        issues = []
        for item in error.errors(include_input=False, include_url=False):
            field = ".".join(
                str(part)
                for part in item["loc"]
                if isinstance(part, int)
                or part
                in Extensions.model_fields
                | Source.model_fields
                | Skill.model_fields
                | Mcp.model_fields
            )
            message = str(item.get("ctx", {}).get("error", item["type"]))
            issues.append(f"{field or 'manifest'} ({message})")
        raise ExtensionConfigError(
            "扩展清单校验失败 " + "、".join(issues[:8])
        ) from None
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        raise ExtensionConfigError("无法读取有效的 UTF-8 TOML 扩展清单") from None
