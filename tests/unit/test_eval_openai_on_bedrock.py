"""OpenAI 版を Bedrock で測る仕組み。AI は呼ばず、作り物の応答で確かめる。"""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals" / "promptfoo"))
import harness  # noqa: E402

LUNA = "us.openai.gpt-6-luna"
STEP1 = {"decision": "warn", "candidates": ["11-xiii"], "reason": "勧誘"}
STEP2 = {"article_id": "11-xiii", "reason": "外部のグループ"}


def chat_response(answer, cached=0):
    return {"id": "x", "object": "chat.completion", "model": LUNA,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False), "refusal": None}}],
            "usage": {"prompt_tokens": 3000, "completion_tokens": 200, "total_tokens": 3200, "prompt_tokens_details": {"cached_tokens": cached}}}


def stream(d):
    raw = json.dumps(d, ensure_ascii=False).encode()
    return StreamingBody(io.BytesIO(raw), len(raw))


@pytest.fixture
def bedrock(monkeypatch):
    """本物の boto3 の部品。送る形が AWS の定義に合うかは boto3 が調べる（通信はしない）"""
    c = boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
    sent = []
    c.meta.events.register("before-parameter-build.bedrock-runtime.InvokeModel", lambda params, **_: sent.append(dict(params)))
    monkeypatch.setattr(harness, "_clients", {})
    monkeypatch.setattr(harness.boto3, "client", lambda *a, **k: c)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with Stubber(c) as stub:
        yield SimpleNamespace(stub=stub, sent=sent)


def as_object(d):
    return json.loads(json.dumps(d), object_hook=lambda x: SimpleNamespace(**x))


def test_bedrock_gets_the_same_request_as_openai(bedrock, monkeypatch):
    """OpenAI に送る要求と 1 文字も違わないこと。違うのは、送り先とモデルの名前だけ"""
    for a in (STEP1, STEP2):
        bedrock.stub.add_response("invoke_model", {"body": stream(chat_response(a)), "contentType": "application/json"})
    on_bedrock = harness.detect("WhatsAppに入って", mode="luna", model=LUNA)

    openai = MagicMock(api_key="x")
    openai.chat.completions.create.side_effect = [as_object(chat_response(a)) for a in (STEP1, STEP2)]
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(harness, "OpenAI", lambda **k: openai)
    direct = harness.detect("WhatsAppに入って", mode="luna")

    to_openai = [c.kwargs for c in openai.chat.completions.create.call_args_list]
    assert [json.loads(s["body"]) for s in bedrock.sent] == [{k: v for k, v in kw.items() if k != "model"} for kw in to_openai]
    assert [s["modelId"] for s in bedrock.sent] == [LUNA, LUNA] and [kw["model"] for kw in to_openai] == ["gpt-6-luna"] * 2
    same = ("error", "is_violation", "article_id", "method")
    assert [on_bedrock[k] for k in same] == [direct[k] for k in same] == [None, True, "11-xiii", "Luna"]


def test_cost_uses_the_bedrock_price(bedrock):
    bedrock.stub.add_response("invoke_model", {"body": stream(chat_response({**STEP1, "decision": "safe"}, cached=1000)), "contentType": "application/json"})
    r = harness.detect("集会の感想です", mode="luna", model=LUNA)
    assert r["is_violation"] is False
    assert r["cost_usd"] == round((2000 * 0.11 + 1000 * 0.011 + 200 * 0.55) / 1e6, 7)


def test_model_that_cannot_be_called_is_not_counted_as_safe(bedrock):
    for _ in range(3):
        bedrock.stub.add_client_error("invoke_model", "AccessDeniedException")
    r = harness.detect("WhatsAppに入って", mode="luna", model=LUNA)
    assert r["is_violation"] is None and "AccessDeniedException" in r["error"]
