"""Amazon Bedrock（Nova）を呼び、決まった形の答えを受け取る。

失敗は「違反なし」にせず、必ず JudgeUnavailable として呼び出し元に返す。
"""
from __future__ import annotations

import os
from typing import Any, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

DEFAULT_MODEL_ID = "us.amazon.nova-lite-v1:0"
DEFAULT_REGION = "us-east-1"
# 1 回 8 秒 × 最大 3 回。待ち時間を足しても、判定の Lambda の上限（60 秒）に収まる
_CONFIG = Config(connect_timeout=2, read_timeout=8, retries={"total_max_attempts": 3, "mode": "standard"})


class JudgeUnavailable(RuntimeError):
    """判定できなかった。code は記録と通知に使う短い理由"""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


def _check(value: Any, schema: dict, path: str) -> None:
    kind = schema.get("type")
    ok = {"string": str, "boolean": bool, "array": list, "object": dict}.get(kind)
    if ok and not isinstance(value, ok):
        raise JudgeUnavailable("malformed", f"{path} の型が違う")
    if "enum" in schema and value not in schema["enum"]:
        raise JudgeUnavailable("malformed", f"{path} が選択肢にない")
    if kind == "object":
        for name in schema.get("required", []):
            if name not in value:
                raise JudgeUnavailable("malformed", f"{path}.{name} がない")
        for name, sub in schema.get("properties", {}).items():
            if name in value:
                _check(value[name], sub, f"{path}.{name}")


class BedrockJson:
    """ツール呼び出しの仕組みで、schema どおりの dict を 1 つ返す"""

    def __init__(self, client: Any = None, model_id: Optional[str] = None):
        self.model_id = model_id or os.environ.get("BEDROCK_MODEL_ID") or DEFAULT_MODEL_ID
        self.client = client or boto3.client("bedrock-runtime", region_name=os.environ.get("BEDROCK_REGION", DEFAULT_REGION), config=_CONFIG)

    def ask(self, user: str, name: str, schema: dict, system: str = "", max_tokens: int = 500) -> dict:
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": [{"role": "user", "content": [{"text": user}]}],
            "inferenceConfig": {"temperature": 0, "maxTokens": max_tokens},
            "toolConfig": {
                "tools": [{"toolSpec": {"name": name, "description": "判定の結果を記録する", "inputSchema": {"json": schema}}}],
                "toolChoice": {"tool": {"name": name}},
            },
        }
        if system:
            kwargs["system"] = [{"text": system}, {"cachePoint": {"type": "default"}}]
        try:
            resp = self.client.converse(**kwargs)
        except ClientError as e:
            raise JudgeUnavailable(e.response.get("Error", {}).get("Code", "ClientError"), str(e)[:200]) from e
        except BotoCoreError as e:
            raise JudgeUnavailable(type(e).__name__, str(e)[:200]) from e

        stop = resp.get("stopReason")
        if stop in ("content_filtered", "guardrail_intervened"):
            raise JudgeUnavailable("refused", stop)
        blocks = ((resp.get("output") or {}).get("message") or {}).get("content") or []
        answer = next((b["toolUse"].get("input") for b in blocks if "toolUse" in b and b["toolUse"].get("name") == name), None)
        if stop == "max_tokens" or answer is None:
            raise JudgeUnavailable("malformed", f"stopReason={stop}")
        _check(answer, schema, name)
        return answer
