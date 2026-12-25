"""自作の評価の実行役と、Nova の記録。AI は呼ばない。"""
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROMPTFOO = Path(__file__).resolve().parents[2] / "evals" / "promptfoo"
sys.path.insert(0, str(PROMPTFOO))
import harness  # noqa: E402
import run_eval  # noqa: E402
import summarize  # noqa: E402


def cases(n):
    return [{"vars": {"id": f"T{i}-ja", "scenario_id": f"T{i}", "language": "ja", "text": f"秘密の本文{i}",
                      "expected_is_violation": i % 2 == 0, "expected_article": "11-xiii" if i % 2 == 0 else ""}} for i in range(n)]


def fake(error=lambda text: None, cost=0.001):
    def detect(text, mode, model):
        e = error(text)
        return {"error": e, "is_violation": None if e else True, "article_id": "11-xiii", "cost_usd": cost, "latency_sec": 1.0,
                "method": "x", "p_warn": None, "article_top3": None, "calls": []}
    return detect


def go(n=10, repeat=1, max_posts=3000, max_usd=1.0, **kw):
    return run_eval.run(cases(n), "luna", None, repeat, 5, max_posts, max_usd, detect=fake(**kw))


def test_every_post_is_judged_and_the_summary_can_read_it(tmp_path, capsys, monkeypatch):
    results, stopped = go(repeat=3)
    assert len(results) == 30 and stopped == ""
    f = tmp_path / "r.json"; f.write_text(json.dumps({"results": {"results": results}}, ensure_ascii=False), encoding="utf-8")
    assert "秘密の本文" not in f.read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["summarize.py", str(f)])
    assert summarize.main() in (0, None)
    out = capsys.readouterr().out
    assert "3 回分。1 回目 10 件" in out and "| 全体 | 10 | 0 | 5 | 1.000 | 0.500 |" in out


def test_stops_at_the_limits():
    r, why = go(max_posts=7); assert len(r) == 7 and "7 件" in why
    r, why = go(n=100, max_usd=0.02); assert 20 <= len(r) <= 25 and "費用" in why


def test_no_post_below_the_limit_is_skipped_by_threads(monkeypatch):
    class Backwards:  # 後ろの投稿から先に動く、いちばん悪い順番
        def __init__(self, workers): pass
        def __enter__(self): return self
        def __exit__(self, *a): return None
        def map(self, f, xs): return [f(x) for x in reversed(list(xs))]
    monkeypatch.setattr(run_eval, "ThreadPoolExecutor", Backwards)
    r, why = go(n=40, max_posts=9)
    assert [x["vars"]["id"] for x in r] == [f"T{i}-ja" for i in range(9)] and "9 件" in why


def test_stops_early_when_nothing_works():
    r, why = go(error=lambda t: "AccessDeniedException"); assert len(r) == 5 and "AccessDenied" in why


def test_one_failure_does_not_stop_the_rest():
    r, why = go(error=lambda t: "x" if t.endswith("1") else None)
    assert len(r) == 10 and why == "" and sum(1 for x in r if x["response"]["output"]["error"]) == 1


def test_nova_tokens_and_cost_are_recorded(monkeypatch):
    c = MagicMock()
    c.converse.return_value = {"output": {"message": {"content": [{"toolUse": {"name": "warn_decision_cands", "input": {"decision": "safe", "candidates": [], "reason": ""}}}]}},
                               "stopReason": "tool_use", "usage": {"inputTokens": 1000, "cacheReadInputTokens": 2000, "outputTokens": 100}}
    monkeypatch.setattr(harness, "_nova", {}); monkeypatch.setattr("app_inspect.services.bedrock_client.boto3.client", lambda *a, **k: c)
    r = harness.detect("x", mode="bedrock_luna")
    assert (r["error"], r["is_violation"], r["calls"][0]["in"]) == (None, False, 3000)
    assert r["cost_usd"] == pytest.approx((1000 * .06 + 2000 * .015 + 100 * .24) / 1e6, abs=1e-7)
