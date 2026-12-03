"""通过 Langfuse 的 OTLP/HTTP 入口发送白名单评测元数据。"""

from dataclasses import dataclass, field
from uuid import uuid4

import httpx


@dataclass(frozen=True)
class Span:
    """同一运行下的一段本地观测。"""

    name: str
    started_ns: int
    ended_ns: int
    attributes: dict[str, str | int | bool] = field(default_factory=dict)


def _attributes(values: dict[str, str | int | bool]) -> list[dict]:
    attributes = []
    for key, value in values.items():
        if type(value) is bool:
            typed = {"boolValue": value}
        elif type(value) is int:
            typed = {"intValue": str(value)}
        else:
            typed = {"stringValue": value}
        attributes.append({"key": key, "value": typed})
    return attributes


class LangfuseExporter:
    """上传调用方构造的脱敏轨迹，错误转换为可继续执行的状态。"""

    def __init__(
        self, client: httpx.Client, *, base_url: str, public_key: str, secret_key: str
    ) -> None:
        url = httpx.URL(base_url)
        if (
            url.scheme != "https"
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("LANGFUSE_BASE_URL 需要无凭据、查询或片段的 HTTPS 地址")
        self._client = client
        self._url = str(url).rstrip("/") + "/api/public/otel/v1/traces"
        self._auth = (public_key, secret_key)

    def publish(self, trace_id: str, root: Span, children: list[Span]) -> bool:
        """返回服务是否完整接收。响应内容和凭据均不进入结果。"""
        root_id = uuid4().hex[:16]
        spans = []
        for span in (root, *children):
            data = {
                "traceId": trace_id,
                "name": span.name,
                "spanId": root_id if span is root else uuid4().hex[:16],
                "kind": 1,
                "startTimeUnixNano": str(span.started_ns),
                "endTimeUnixNano": str(span.ended_ns),
                "attributes": _attributes(span.attributes),
            }
            if span is not root:
                data["parentSpanId"] = root_id
            spans.append(data)
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": _attributes({"service.name": "reviewguard-eval"})
                    },
                    "scopeSpans": [
                        {"scope": {"name": "reviewguard.eval"}, "spans": spans}
                    ],
                }
            ]
        }
        try:
            response = self._client.post(
                self._url,
                json=payload,
                auth=self._auth,
                timeout=5,
                follow_redirects=False,
                headers={"x-langfuse-ingestion-version": "4"},
            )
            response.raise_for_status()
            body = response.json() if response.content else {}
            partial = body.get("partialSuccess", {})
            return int(partial.get("rejectedSpans", 0)) == 0
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            return False
