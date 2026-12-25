#!/usr/bin/env python3
"""公開してはいけないものが、運営の版より後のコミットに混ざっていないかを調べる。

使い方: python tools/check_leaks.py [--base <コミット>]

- 鍵とトークン、Slack の Webhook の URL、AWS のアカウント番号、メールアドレス
- 評価用の投稿の本文。本文そのものは置かず、ハッシュ値（tools/private_text_hashes.txt）と照らす
- 評価用のデータのファイル（evals/promptfoo/datasets/ と output/）

途中で消した行も履歴に残るので、作業ツリーではなく、コミットごとに足された行を全部見る。
見つけた値は表示しない。場所だけを出す。
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

BASE = "ef070f560d889f658b4726da38ba254c96783b8b"  # フォーク元（matsuolab/lecture_slack_inspection の main）
HASHES = Path(__file__).resolve().parent / "private_text_hashes.txt"
FORBIDDEN_PATHS = re.compile(r"^evals/promptfoo/(datasets|output)/|(^|/)\.env($|\.(?!sample))")
PATTERNS = {
    "Slack のトークン": re.compile(r"xox[abeoprs]-[0-9A-Za-z-]{10,}|xapp-[0-9A-Za-z-]{10,}"),
    "Slack の Webhook": re.compile(r"hooks\.slack\.com/(services|workflows)/[A-Z0-9]{6,}"),
    "OpenAI などのキー": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "Notion の鍵": re.compile(r"\b(secret|ntn)_[A-Za-z0-9]{30,}"),
    "GitHub のトークン": re.compile(r"\b(gh[opsur]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    "AWS のキー": re.compile(r"\b(AKIA|ASIA)[A-Z0-9]{16}\b|bedrock-api-key-[A-Za-z0-9+/=]{20,}"),
    "AWS のアカウント番号": re.compile(r"arn:aws[a-z-]*:[a-z0-9-]*:[a-z0-9-]*:(?!0{12}|1{12}|123456789012)\d{12}:|(?<!\d)(?!0{12}|1{12}|123456789012)\d{12}\.dkr\.ecr"),
    "秘密鍵": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "メールアドレス": re.compile(r"\b[\w.+-]+@(?!example\.|users\.noreply\.github\.com|anthropic\.com)[\w-]+\.[a-z]{2,}\b(?!/)"),
}


def digest(text: str) -> str:
    return hashlib.sha256("".join(text.split()).encode("utf-8")).hexdigest()


def pieces(line: str) -> set[str]:
    """行の中で、投稿の本文になりうる部分: 行全体、引用符の中、カンマ区切りの 1 つ"""
    out = {line, *line.split(","), *re.findall(r'"((?:[^"\\]|\\.)*)"', line), *re.findall(r"'((?:[^'\\]|\\.)*)'", line)}
    return {p.strip().strip("\"'") for p in out}


def problems(path: str, line: str, hashes: set[str]) -> list[str]:
    found = [name for name, rx in PATTERNS.items() if rx.search(line)]
    if hashes and any(len(p) >= 8 and digest(p) in hashes for p in pieces(line)):
        found.append("評価用の投稿の本文")
    return found


def added_lines(base: str):
    """(コミット, ファイル, 足された行) を、base より後の全コミットから出す"""
    log = subprocess.run(["git", "-c", "core.quotePath=false", "log", "-p", "-m", "--no-color", "--no-ext-diff", "--no-renames", "--format=%x00%h", f"{base}..HEAD"],
                         capture_output=True, text=True, errors="replace", check=True).stdout
    commit = path = ""
    in_hunk = False
    for line in log.split("\n"):
        if line.startswith("\0"):
            commit, in_hunk = line[1:], False
        elif line.startswith("diff --git "):
            in_hunk = False
        elif not in_hunk and line.startswith("+++ "):
            path = line[4:].removeprefix("b/").rstrip("\t")
            yield commit, path, ""
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            yield commit, path, line[1:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    a = ap.parse_args()
    hashes = set(HASHES.read_text().split()) if HASHES.exists() else set()
    if not hashes:
        print("投稿の本文のハッシュ値がない（tools/private_text_hashes.txt）", file=sys.stderr)
        return 1
    n, bad = 0, set()
    for commit, path, line in added_lines(a.base):
        n += 1
        if FORBIDDEN_PATHS.search(path):
            bad.add((commit, path, "置いてはいけないファイル"))
        bad.update((commit, path, p) for p in problems(path, line, hashes))
    for b in sorted(bad):
        print("NG", *b)
    print(f"{n} 行を調べた。混入 {len(bad)} 件")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
