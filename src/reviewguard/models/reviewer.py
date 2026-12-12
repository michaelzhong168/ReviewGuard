"""把百炼请求、用量和错误转换为审查用例的输入输出。"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace

from reviewguard.config.settings import ConfigError, ReviewConfig, load_config
from reviewguard.context.review import ReviewPrompt
from reviewguard.models.bailian import (
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMResponseTooLargeError,
    LLMTimeoutError,
    LLMToolUnsupportedError,
    LLMTruncatedError,
    generate_agent_turn,
    generate_json,
)
from reviewguard.review.single import ReviewModelResult, ReviewStageError
from reviewguard.schemas.agent import AgentHistory
from reviewguard.schemas.model import ModelTurn, TokenUsage, ToolDefinition
from reviewguard.schemas.review import ReviewTokenUsage


@dataclass(frozen=True)
class ReviewModel:
    """持有一次审查或工作流单轮调用所需的配置与输出限制。"""

    config: ReviewConfig
    model: str
    max_output_tokens: int

    @classmethod
    def load(
        cls,
        model: str,
        max_output_tokens: int,
        overrides: Mapping[str, str] | None,
        remaining: float,
    ) -> "ReviewModel":
        """仅在有审查内容时读取凭据，并按剩余预算限制请求超时。"""
        if remaining <= 0:
            raise ReviewStageError("deadline_exceeded", "审查已到期")
        with _map_errors():
            config = load_config(overrides=overrides)
        timeout = min(config.timeout_seconds, remaining)
        return cls(replace(config, timeout_seconds=timeout), model, max_output_tokens)

    def review(self, prompt: ReviewPrompt) -> ReviewModelResult:
        """请求一次结构化审查结果。"""
        with _map_errors():
            result = generate_json(
                self.config,
                model=self.model,
                system_prompt=prompt.system_message,
                prompt=prompt.user_message,
                max_output_tokens=self.max_output_tokens,
            )
        return ReviewModelResult(result.text, _report_usage(result.usage))

    async def turn(
        self,
        history: AgentHistory,
        tools: tuple[ToolDefinition, ...],
        *,
        classify_rate_limit: bool = False,
    ) -> ModelTurn:
        """执行一轮工具调用，仅对支持重试的工作流单独标识限流。"""
        with _map_errors(classify_rate_limit=classify_rate_limit):
            return await generate_agent_turn(
                history,
                tools,
                config=self.config,
                model=self.model,
                max_output_tokens=self.max_output_tokens,
            )


@contextmanager
def _map_errors(*, classify_rate_limit: bool = False) -> Iterator[None]:
    try:
        yield
    except ConfigError as error:
        raise ReviewStageError("model_configuration_invalid", str(error)) from None
    except LLMTimeoutError as error:
        raise ReviewStageError("model_timeout", str(error)) from None
    except LLMToolUnsupportedError as error:
        raise ReviewStageError("model_tools_unsupported", str(error)) from None
    except LLMRequestError as error:
        code = (
            "model_rate_limited"
            if classify_rate_limit and isinstance(error, LLMRateLimitError)
            else "model_request_failed"
        )
        raise ReviewStageError(code, str(error)) from None
    except LLMResponseError as error:
        code = "model_response_invalid"
        if isinstance(error, LLMResponseTooLargeError):
            code = "model_response_too_large"
        elif isinstance(error, LLMTruncatedError):
            code = "model_truncated"
        elif isinstance(error, LLMRefusalError):
            code = "model_refused"
        raise ReviewStageError(
            code, str(error), usage=_report_usage(error.usage)
        ) from None


def _report_usage(usage: TokenUsage | None) -> ReviewTokenUsage | None:
    if usage is None:
        return None
    return ReviewTokenUsage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
    )
