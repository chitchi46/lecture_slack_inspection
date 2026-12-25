"""改善前の基準（経路 B の手順のまま、モデルだけ Nova にする）。AI は呼ばず、作り物の応答で確かめる。"""
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.exceptions import ReadTimeoutError
from botocore.stub import ANY, Stubber

from app_inspect.services.bedrock_client import BedrockJson, JudgeUnavailable
from app_inspect.services.violation_detector import ViolationDetector

WARN = {"decision": "warn", "candidates": ["11-xiii", "11-v"], "reason": "勧誘"}
SCHEMA = {"type": "object", "properties": {"decision": {"type": "string", "enum": ["warn", "safe"]}}, "required": ["decision"]}


def reply(answer, name="warn_decision_cands", stop="tool_use"):
    return {"output": {"message": {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": name, "input": answer}}]}},
            "stopReason": stop, "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}


def real_client():
    """本物の boto3 の部品。送る形が AWS の定義に合うかは boto3 が調べる（通信はしない）"""
    return boto3.client("bedrock-runtime", region_name="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")


def detector(client):
    return ViolationDetector(None, "unused", detection_mode="bedrock_luna", bedrock=BedrockJson(client=client))


def test_request_matches_the_aws_definition():
    c = real_client()
    with Stubber(c) as s:
        for r in (reply(WARN), reply({"article_id": "11-v", "reason": "宗教"}, name="article_choice")):
            s.add_response("converse", r, {"modelId": "us.amazon.nova-lite-v1:0", "messages": ANY, "toolConfig": ANY,
                                           "inferenceConfig": {"temperature": 0, "maxTokens": 500}})
        r = detector(c).detect("集会に来て")
        s.assert_no_pending_responses()
    assert (r.is_violation, r.article_id, r.method) == (True, "11-v", "Nova-base")


def test_nova_reads_the_same_text_as_openai():
    openai, nova = MagicMock(), MagicMock()
    openai.chat.completions.create.side_effect = nova.converse.side_effect = RuntimeError("stop")
    ViolationDetector(openai, "gpt-6-luna", detection_mode="luna").detect("WhatsAppに入って")
    detector(nova).detect("WhatsAppに入って")
    assert (openai.chat.completions.create.call_args.kwargs["messages"][0]["content"]
            == nova.converse.call_args.kwargs["messages"][0]["content"][0]["text"])


def test_schema_has_only_what_nova_accepts():
    c = MagicMock(); c.converse.return_value = reply({**WARN, "decision": "safe"})
    detector(c).detect("x")
    schema = c.converse.call_args.kwargs["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert set(schema) == {"type", "properties", "required"}


def client_error(code):
    c = real_client(); s = Stubber(c); s.add_client_error("converse", code); s.activate(); return c


def answers(resp):
    c = MagicMock(); c.converse.return_value = resp; return c


def timeout():
    c = MagicMock(); c.converse.side_effect = ReadTimeoutError(endpoint_url="https://example.invalid"); return c


@pytest.mark.parametrize("make,code", [
    (lambda: client_error("ThrottlingException"), "ThrottlingException"),
    (lambda: client_error("AccessDeniedException"), "AccessDeniedException"),
    (timeout, "ReadTimeoutError"),
    (lambda: answers(reply({"decision": "safe"}, stop="content_filtered")), "refused"),
    (lambda: answers(reply({"decision": "safe"}, stop="max_tokens")), "malformed"),
    (lambda: answers({"output": {"message": {"content": [{"text": "安全です"}]}}, "stopReason": "end_turn"}), "malformed"),
    (lambda: answers(reply({"decision": "maybe"})), "malformed"),
    (lambda: answers(reply({})), "malformed"),
    (lambda: answers(reply({"decision": True})), "malformed"),
], ids=["上限", "権限なし", "時間切れ", "断られた", "途中で切れた", "形が違う", "選択肢にない", "項目が欠けた", "型が違う"])
def test_bad_answer_is_reported_as_unavailable(make, code):
    with pytest.raises(JudgeUnavailable) as e:
        BedrockJson(client=make()).ask("x", "warn_decision_cands", SCHEMA)
    assert e.value.code == code
