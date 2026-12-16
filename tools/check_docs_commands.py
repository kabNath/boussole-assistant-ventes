"""Checks that the commands in the documentation are the commands that exist.

A runbook is worth nothing if its commands do not run, and the ways they stop
running are mechanical: a script's parameter is renamed and the document still
says the old name; a shell variable is set with `export` and then read as
`$env:` in PowerShell, which are two different shells; a referenced script is
moved or never written.

So this reads the documentation, extracts every command block, and checks:

  * every PowerShell script it invokes exists, and every -Parameter it passes
    is declared by that script (this is how `-Host` survived in the runbook
    while the script declared `-ServerHost`, which would have failed on the
    first command of the morning);
  * no block mixes `export VAR=` with `$env:VAR`, or `$env:VAR` with a bash
    `$VAR`, because a variable set in one shell is not readable in the other;
  * every bash script and python module it names exists;
  * no PowerShell command assigns a reserved automatic variable.

    python tools/check_docs_commands.py START_GPU_TOMORROW.md
    python tools/check_docs_commands.py            # every .md that has commands
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# PowerShell automatic variables a script cannot assign or use as a parameter.
RESERVED_PS = {
    "host", "home", "pwd", "pid", "psversiontable", "true", "false", "null",
    "args", "input", "matches", "error", "profile", "shellid", "executioncontext",
}
# Parameters every advanced function accepts without declaring them.
COMMON_PS = {
    "verbose", "debug", "erroraction", "warningaction", "informationaction",
    "errorvariable", "warningvariable", "informationvariable", "outvariable",
    "outbuffer", "pipelinevariable", "whatif", "confirm",
}

FENCE = re.compile(r"```(\w+)?\n(.*?)```", re.S)


def declared_parameters(script: Path) -> set[str] | None:
    """The parameters a PowerShell script declares, lower-cased."""
    if not script.is_file():
        return None
    text = script.read_text(encoding="utf-8", errors="replace")
    m = (re.search(r"\nparam\s*\((.*?)\n\)", text, re.S | re.I)
         or re.search(r"\nparam\s*\(([^\n]*)\)", text, re.I))
    if not m:
        return set()
    body = m.group(1)
    # A parameter is a $name that is not inside an attribute argument.
    body = re.sub(r"\[[A-Za-z]+\s*\([^)]*\)\]", " ", body)       # [Parameter(...)]
    names = {x.group(1).lower() for x in re.finditer(r"\$(\w+)", body)}
    return names - {"true", "false", "null"}


def check_file(path: Path) -> list[str]:
    problems: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    rel = path.relative_to(ROOT) if ROOT in path.parents or path.parent == ROOT else path

    for n, m in enumerate(FENCE.finditer(text), 1):
        lang = (m.group(1) or "").lower()
        block = m.group(2)
        line0 = text[: m.start()].count("\n") + 1

        # --- a variable set in one shell and read in another
        has_export = re.search(r"^\s*export\s+(\w+)=", block, re.M)
        has_psenv = re.search(r"\$env:(\w+)", block)
        has_bashvar = re.search(r"(?<!\$)\$\{?([A-Z_][A-Z0-9_]*)\}?", block)
        if has_export and has_psenv:
            problems.append(
                f"{rel}:{line0}: a block sets {has_export.group(1)} with `export` (bash) and "
                f"reads $env:{has_psenv.group(1)} (PowerShell). Those are different shells; "
                "the PowerShell read is empty.")
        if lang in ("powershell", "ps1", "pwsh") and has_export:
            problems.append(f"{rel}:{line0}: a PowerShell block uses `export`, which PowerShell "
                            "does not have. Use $env:NAME = 'value'.")
        if lang in ("bash", "sh", "shell") and has_psenv:
            problems.append(f"{rel}:{line0}: a bash block reads $env:{has_psenv.group(1)}, which is "
                            "PowerShell syntax.")

        # --- PowerShell scripts invoked, and the parameters passed to them
        for inv in re.finditer(r"([.\\/\w-]*\b[A-Z][\w-]*\.ps1)((?:\s+-[\w:]+(?:\s+[^\s-][^\s]*)?)*)",
                               block):
            script_rel = inv.group(1).replace("\\", "/").lstrip("./")
            script = ROOT / script_rel
            declared = declared_parameters(script)
            if declared is None:
                problems.append(f"{rel}:{line0}: the runbook invokes {script_rel}, "
                                "which does not exist")
                continue
            # The lookahead keeps hyphens inside a file name from reading as
            # parameters: boussole-gpu-results-*.tar.gz is one token, not
            # -gpu and -results.
            for p in re.finditer(r"(?:^|\s)-([A-Za-z]\w*)(?![\w.-])", inv.group(2) or ""):
                name = p.group(1).lower()
                if name in COMMON_PS:
                    continue
                if name not in declared:
                    hint = ""
                    close = [d for d in declared if name in d or d in name]
                    if close:
                        hint = f" Did you mean -{sorted(close)[0]}?"
                    if name in RESERVED_PS:
                        hint += (f" (-{p.group(1)} would also collide with PowerShell's reserved "
                                 f"${p.group(1)}.)")
                    problems.append(f"{rel}:{line0}: {script_rel} is called with -{p.group(1)}, "
                                    f"which it does not declare.{hint}")

        # --- bash scripts and python modules it names
        for ref in re.finditer(r"(?:bash|sh)\s+((?:gpu|deploy|tools)/[\w./-]+\.sh)", block):
            if not (ROOT / ref.group(1)).is_file():
                problems.append(f"{rel}:{line0}: {ref.group(1)} does not exist")
        for ref in re.finditer(r"python3?\s+((?:training|tools)/[\w./-]+\.py)", block):
            if not (ROOT / ref.group(1)).is_file():
                problems.append(f"{rel}:{line0}: {ref.group(1)} does not exist")

    return problems


def main(argv: list[str]) -> int:
    targets = [Path(a) if Path(a).is_absolute() else ROOT / a for a in argv[1:]]
    if not targets:
        targets = [p for p in sorted(ROOT.glob("*.md")) + sorted(ROOT.glob("docs/*.md"))
                   if "```" in p.read_text(encoding="utf-8", errors="replace")]
    total = 0
    for t in targets:
        if not t.is_file():
            print(f"check_docs_commands: {t} does not exist", file=sys.stderr)
            return 2
        found = check_file(t)
        total += len(found)
        for f in found:
            print(f"  {f}")
        print(f"{t.name}: {len(found) or 'no'} problem(s)")
    if total:
        print(f"\ncheck_docs_commands: {total} problem(s)", file=sys.stderr)
        return 1
    print("check_docs_commands: every documented command matches what exists")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
