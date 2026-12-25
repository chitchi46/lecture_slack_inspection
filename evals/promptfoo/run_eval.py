#!/usr/bin/env python3
"""promptfoo を使わずに評価する。判定は harness.detect（本番のコード）で行い、結果は summarize.py が読める形で書く。

使い方（evals/promptfoo/ で）:
    python run_eval.py datasets/eval_posts.csv --mode bedrock_luna --model us.amazon.nova-lite-v1:0 --repeat 3 -o output/lite.json
    python run_eval.py datasets/eval_posts.csv --mode luna --model us.openai.gpt-6-luna --repeat 3 -o output/luna.json
    python summarize.py output/lite.json

- 結果のファイルに、投稿の本文は書かない（id と判定だけ）
- 判定の数（--max-posts）か費用（--max-usd）の上限に当たると、そこで止める
- 始めの 5 件が全部失敗したら止める（権限やモデル名の誤りで、全件を無駄に呼ばないため）
- 終了コード: 0 は全件を判定できた、1 は判定できない投稿があった、2 は途中で止めた
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import harness  # noqa: E402
from load_dataset import ARTICLES, read_rows, to_testcases  # noqa: E402

PROBE = 5


def run(cases: list[dict], mode: str, model: str | None, repeat: int, workers: int, max_posts: int, max_usd: float,
        detect=harness.detect) -> tuple[list[dict], str]:
    """(結果, 止めた理由) を返す。止めなかったときの理由は空"""
    jobs = [c["vars"] for _ in range(repeat) for c in cases]
    over = len(jobs) > max_posts
    jobs = jobs[:max_posts]  # 並列で動かす前に切る。途中で数えると、上限の手前の投稿が抜けることがある
    results: list[dict | None] = [None] * len(jobs)
    state = {"usd": 0.0, "stop": ""}
    lock = threading.Lock()

    def one(i: int) -> None:
        with lock:
            if state["stop"]:
                return
        v = jobs[i]
        out = detect(v["text"], mode=mode, model=model)
        results[i] = {"vars": {k: x for k, x in v.items() if k != "text"}, "response": {"output": out}}
        with lock:
            state["usd"] += out["cost_usd"]
            if state["usd"] >= max_usd and not state["stop"]:
                state["stop"] = f"費用の上限（{max_usd} ドル）"

    n_probe = min(PROBE, len(jobs))
    for i in range(n_probe):
        one(i)
    probe = [r for r in results[:n_probe] if r]
    if probe and all(r["response"]["output"]["error"] for r in probe):
        state["stop"] = f"始めの {len(probe)} 件が全部失敗: {probe[-1]['response']['output']['error']}"
    if not state["stop"]:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, range(n_probe, len(jobs))))
    done = [r for r in results if r]
    if len(done) < len(jobs):
        return done, state["stop"]
    return done, f"判定の数の上限（{max_posts} 件）" if over else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--mode", required=True, choices=sorted(harness.MODELS))
    ap.add_argument("--model")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max-posts", type=int, default=3000)
    ap.add_argument("--max-usd", type=float, default=1.0)
    ap.add_argument("-o", "--output", type=Path, required=True)
    a = ap.parse_args()
    article_ids = {x["id"] for x in json.loads(ARTICLES.read_text(encoding="utf-8"))["articles"]}
    cases = to_testcases(read_rows(a.dataset), article_ids)
    results, stopped = run(cases, a.mode, a.model, a.repeat, a.workers, a.max_posts, a.max_usd)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"results": {"results": results}}, ensure_ascii=False), encoding="utf-8")
    failed = sum(1 for r in results if r["response"]["output"]["error"])
    usd = sum(r["response"]["output"]["cost_usd"] for r in results)
    print(f"{len(results)}/{len(cases) * a.repeat} 件を判定（失敗 {failed}）・{usd:.4f} ドル・{a.output}")
    if stopped:
        print(f"途中で止めた: {stopped}", file=sys.stderr)
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
