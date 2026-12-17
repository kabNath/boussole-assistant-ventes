"""Refuses to let real data, secrets or generated artefacts reach Git.

This repository is synthetic-only by policy. Two things are easy to do by
accident and hard to undo: committing a real sales extract under the name the
app already expects, and committing a tunnel URL or password. Once either is in
the history, removing it means rewriting the history.

Run it by hand, in CI, or as a pre-commit hook:

    python tools/privacy_check.py                 # checks what is staged
    python tools/privacy_check.py --all           # checks every tracked file

To install as a hook (one line, reversible — delete the file to undo):

    printf '#!/bin/sh\\nexec python tools/privacy_check.py\\n' > .git/hooks/pre-commit
    chmod +x .git/hooks/pre-commit

Exit code 0 = clean, 1 = something must not be committed.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# Files allowed to be large data files, because they are known synthetic.
ALLOWED_DATA = {"demo/demo_sales.csv", "demo/demo_sales_b.csv"}
MAX_DATA_BYTES = 5 * 1024 * 1024

# A credential-shaped assignment whose value is not a placeholder. Caught
# nothing for a published doc that set BOUSSOLE_USER to a real first name as
# its example: not a secret, so no secret pattern matched, but the author's
# own name in a public repository all the same -- and scrubbed out of the run
# logs by the same release that left it standing in the documentation.
EXAMPLE_IDENTITY = re.compile(
    r"""(?:BOUSSOLE_USER|APP_USER|ADMIN_USER|DB_USER|USERNAME)\s*=\s*["']([^"'<$][^"']{1,40})["']""")
PLACEHOLDERS = re.compile(
    r"^(?:your|my|<|\$|\{|changeme|example|placeholder|user\b|username\b"
    r"|admin\b|test|demo\b|boussole\b|root\b|someone\b|name\b|alice\b|bob\b)",
    re.I)

SECRET_PATTERNS = [
    (r"(?i)\bapi[_-]?key\s*[:=]\s*['\"][^'\"]{8,}", "an API key"),
    (r"(?i)\b(password|passwd|secret)\s*[:=]\s*['\"][^'\"]{4,}", "a password or secret"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "a private key"),
    (r"\bghp_[A-Za-z0-9]{20,}", "a GitHub token"),
    (r"\bgithub_pat_[A-Za-z0-9_]{20,}", "a GitHub fine-grained token"),
    (r"\bsk-[A-Za-z0-9]{20,}", "an OpenAI-style key"),
    (r"\bAKIA[0-9A-Z]{16}\b", "an AWS access key id"),
    (r"https://[a-z0-9-]+\.trycloudflare\.com", "a public quick-tunnel URL"),
]
SUSPICIOUS_NAME = re.compile(
    r"(_real\.|_client|_customer|_confidential|_prod\.|_production\.|/private/|/data/real/)",
    re.IGNORECASE)
GENERATED = re.compile(r"(-journal$|-wal$|-shm$|^demo/.*\.db$|^tunnel.*\.log$)")

# A line carrying this marker is exempt. It has to be written on the line
# itself, so every exemption is visible in review and in `git blame`.
ALLOW_PRAGMA = "privacy-check: allow"

TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml",
                 ".cfg", ".ini", ".html", ".css", ".js", ".sh", ".sql", ".env"}


def git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], capture_output=True, text=True)
    return [line for line in out.stdout.splitlines() if line.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="check every tracked file, not just the staged ones")
    a = ap.parse_args()

    files = git("ls-files") if a.all else git("diff", "--cached", "--name-only")
    if not files:
        print("privacy_check: nothing to check.")
        return 0

    problems: list[str] = []
    for f in files:
        p = Path(f)
        if GENERATED.search(f):
            problems.append(f"{f}: generated artefact, must not be committed")
        if SUSPICIOUS_NAME.search("/" + f):
            problems.append(f"{f}: name suggests real data; confirm, then rename or ignore it")
        if not p.exists():
            continue
        size = p.stat().st_size
        if size > MAX_DATA_BYTES and f not in ALLOWED_DATA:
            problems.append(f"{f}: {size/1e6:.1f} MB data file not on the synthetic allow-list")
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        for pattern, what in SECRET_PATTERNS:
            for m in re.finditer(pattern, text):
                idx = text[:m.start()].count("\n")
                # An explicit, reviewable exemption: the line must say so itself.
                if ALLOW_PRAGMA in lines[idx]:
                    continue
                problems.append(f"{f}:{idx + 1}: looks like {what}")

        for m in EXAMPLE_IDENTITY.finditer(text):
            value = m.group(1)
            if PLACEHOLDERS.match(value):
                continue
            idx = text[:m.start()].count("\n")
            if ALLOW_PRAGMA in lines[idx]:
                continue
            problems.append(
                f"{f}:{idx + 1}: a username example set to {value!r}, which reads as a "
                f"real name rather than a placeholder. Use <your-username>.")

    if problems:
        print("privacy_check FAILED — these must not reach Git:\n")
        for pr in problems:
            print(f"  - {pr}")
        print("\nIf one is a false positive, add it to ALLOWED_DATA or adjust the "
              "pattern in tools/privacy_check.py, deliberately and in its own commit.")
        return 1

    print(f"privacy_check: {len(files)} file(s) checked, nothing to report.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
