"""验证配置加载的优先级、校验和脱敏行为。"""

import logging
import os

import pytest

from reviewguard.config.settings import ConfigError, load_config

API_KEY = "DASHSCOPE_API_KEY"
TIMEOUT = "REVIEWGUARD_TIMEOUT_SECONDS"
BASE_URL = "LLM_BASE_URL"
FAKE_KEY = "fake-review-key"
BEIJING_URL = "https://llm-example.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"


def test_loads_environment_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # 在导入之后修改环境变量，确认每次加载都会读取当前环境。
    monkeypatch.setenv(API_KEY, f" {FAKE_KEY} ")
    monkeypatch.delenv(TIMEOUT, raising=False)

    config = load_config()
    assert config.api_key.get_secret_value() == FAKE_KEY
    assert config.timeout_seconds == 30.0

    monkeypatch.setenv(TIMEOUT, "2.5")
    assert load_config().timeout_seconds == 2.5
    assert config.timeout_seconds == 30.0


def test_overrides_take_precedence_per_field(monkeypatch: pytest.MonkeyPatch) -> None:
    # 只显式覆盖部分配置，核对其余字段仍来自环境变量。
    monkeypatch.setenv(API_KEY, FAKE_KEY)
    monkeypatch.setenv(TIMEOUT, "6")

    config = load_config(overrides={API_KEY: "fake-override-key"})
    assert config.api_key.get_secret_value() == "fake-override-key"
    assert config.timeout_seconds == 6.0

    config = load_config(overrides={TIMEOUT: "4.5"})
    assert config.api_key.get_secret_value() == FAKE_KEY
    assert config.timeout_seconds == 4.5
    assert os.environ[TIMEOUT] == "6"
    assert os.environ[API_KEY] == FAKE_KEY


def test_model_base_url_uses_environment_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 分别从环境和显式参数提供模型地址，核对覆盖顺序。
    monkeypatch.setenv(API_KEY, FAKE_KEY)
    monkeypatch.setenv(BASE_URL, f" {BEIJING_URL} ")
    singapore_url = (
        "https://llm-example.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1/"
    )

    assert load_config().base_url == BEIJING_URL
    assert load_config(overrides={BASE_URL: singapore_url}).base_url == singapore_url


@pytest.mark.parametrize(
    "value",
    [
        "http://localhost:8080/compatible-mode/v1",
        "https://example.invalid:8443/compatible-mode/v1/",
    ],
)
def test_base_url_accepts_http_and_https_with_explicit_port(value: str) -> None:
    # 验证带显式端口的 HTTP 和 HTTPS 地址可以用于模型服务。
    assert load_config(overrides={API_KEY: FAKE_KEY, BASE_URL: value}).base_url == value


def test_blank_model_url_is_unconfigured() -> None:
    # 空白模型地址应被视为尚未配置。
    assert load_config(overrides={API_KEY: FAKE_KEY, BASE_URL: " "}).base_url is None


def test_missing_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    # 移除环境中的密钥，核对调用方收到缺少配置的诊断。
    monkeypatch.delenv(API_KEY, raising=False)
    with pytest.raises(ConfigError, match=API_KEY):
        load_config()


@pytest.mark.parametrize("value", ["", " \t"])
def test_blank_key_override_is_rejected(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    # 显式传入空白密钥时应报错，避免悄悄回退到环境中的旧密钥。
    monkeypatch.setenv(API_KEY, FAKE_KEY)
    with pytest.raises(ConfigError, match=API_KEY):
        load_config(overrides={API_KEY: value})


@pytest.mark.parametrize("value", ["", "0", "-1", "NaN", "inf", "fake-invalid-value"])
def test_invalid_timeout_is_rejected(value: str) -> None:
    # 覆盖多种非法超时值，防止无效配置进入模型调用。
    with pytest.raises(ConfigError, match=TIMEOUT):
        load_config(overrides={API_KEY: FAKE_KEY, TIMEOUT: value})


def test_logs_hide_credentials_and_invalid_values(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 在凭据和非法配置中使用可识别的样例值，核对日志与异常是否脱敏。
    monkeypatch.delenv(TIMEOUT, raising=False)
    config = load_config(overrides={API_KEY: FAKE_KEY})
    logger = logging.getLogger(__name__)
    logger.warning("config=%s repr=%r key=%s", config, config, config.api_key)

    invalid_value = "fake-sensitive-invalid-value"
    try:
        load_config(overrides={API_KEY: FAKE_KEY, TIMEOUT: invalid_value})
    except ConfigError:
        logger.exception("配置加载失败")
    else:
        pytest.fail("应拒绝无效的超时值")

    assert FAKE_KEY not in caplog.text
    assert invalid_value not in caplog.text
    assert "**********" in caplog.text
    assert TIMEOUT in caplog.text
