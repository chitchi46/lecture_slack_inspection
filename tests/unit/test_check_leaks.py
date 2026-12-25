"""公開してはいけないものの検査。鍵の見本は、その場で組み立てる（このファイル自身が検査に引っかからないように）"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_leaks  # noqa: E402

BAD = {
    "Slack のトークン": "xoxb" + "-1234567890-abcdefghij",
    "Slack の Webhook": "https://hooks.slack" + ".com/services/T0ABCDEFG/B0ABCDEFG/x",
    "OpenAI などのキー": "sk" + "-proj-abcdefghijklmnopqrstuvwxyz",
    "Notion の鍵": "ntn" + "_" + "a1" * 20,
    "GitHub のトークン": "ghp" + "_" + "a1" * 18,
    "AWS のキー": "AKIA" + "ABCDEFGHIJKLMNOP",
    "AWS のアカウント番号": "arn:aws:iam::" + "987654321098" + ":role/x",
    "秘密鍵": "-----BEGIN RSA " + "PRIVATE KEY-----",
    "メールアドレス": "someone" + "@gmail.com",
}


@pytest.mark.parametrize("name,value", BAD.items(), ids=BAD.keys())
def test_each_kind_is_found(name, value):
    assert name in check_leaks.problems("a.py", f'x = "{value}"', set())


@pytest.mark.parametrize("line", ["arn:aws:iam::123456789012:role/x", "uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
                                  "user@example.com", "secret_name_env_key", "xoxb-test", "@pytest.fixture"])
def test_harmless_lines_pass(line):
    assert check_leaks.problems("a.py", line, set()) == []


@pytest.mark.parametrize("line", ["これは秘密の投稿です", 'text = "これは秘密の投稿です"', "W01-ja,W01,ja,これは秘密の投稿です,true", "  これは 秘密の投稿です  "])
def test_private_post_is_found_by_hash(line):
    assert check_leaks.problems("a.csv", line, {check_leaks.digest("これは秘密の投稿です")}) == ["評価用の投稿の本文"]


def git(cwd, *args):
    return subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo, name, text):
    p = repo / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text, encoding="utf-8")
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "x")


@pytest.mark.parametrize("name,text", [("a.py", BAD["AWS のキー"]), ("evals/promptfoo/datasets/x.csv", "a"), ("evals/promptfoo/output/結果.json", "a"), (".env", "a")])
def test_removed_leak_is_still_found_in_history(tmp_path, monkeypatch, name, text):
    git(tmp_path, "init", "-q"); commit(tmp_path, "ok.txt", "ok"); base = git(tmp_path, "rev-parse", "HEAD")
    monkeypatch.chdir(tmp_path); monkeypatch.setattr(sys, "argv", ["x", "--base", base])
    commit(tmp_path, "b.txt", "普通の行"); assert check_leaks.main() == 0
    commit(tmp_path, name, text); commit(tmp_path, name, "消した" if name == "a.py" else "")
    assert check_leaks.main() == 1


def test_missing_hash_list_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(check_leaks, "HASHES", tmp_path / "none"); monkeypatch.setattr(sys, "argv", ["x"])
    assert check_leaks.main() == 1
