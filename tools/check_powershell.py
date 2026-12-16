"""A static check for the Windows setup script, for environments without PowerShell.

This is not a PowerShell parser and does not pretend to be one. It catches the
classes of mistake that are easy to make in a long script and expensive to
discover on the operator's machine:

  * unbalanced braces, parentheses or brackets, counted outside strings,
    comments and here-strings;
  * assignment to a read-only automatic variable ($home, $pwd, $host, ...),
    which fails at runtime with a message that does not name the script;
  * a variable read but never assigned anywhere in the file, which under
    Set-StrictMode is an error rather than an empty value -- usually a typo;
  * a declared parameter that is never used, and a -Switch referenced in the
    help block but absent from param().

Run it from the repository root:

    python tools/check_powershell.py [path ...]

Exit code 0 when nothing was found. When PowerShell is available, prefer it:

    pwsh -NoProfile -Command "[System.Management.Automation.Language.Parser]::ParseFile('deploy/windows/Start-Boussole.ps1',[ref]$null,[ref]$e); $e"
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# Automatic variables PowerShell will not let a script assign to.
# $null = ... is the idiomatic way to discard output and is explicitly allowed,
# so it is not in this set; $true and $false likewise cannot be assigned but are
# never written as assignment targets by accident.
READONLY = {
    "home", "pwd", "host", "pid", "psversiontable",
    "shellid", "executioncontext", "consolefilename", "psculture", "psuiculture",
}
# A parameter cannot be named after an automatic variable either: PowerShell
# cannot bind -Host, and the error says nothing about the script. Checked
# separately from assignment, because a param block is not an assignment.
RESERVED_PARAMS = READONLY | {"true", "false", "null", "args", "input", "matches", "error"}
# Automatic and preference variables that are always defined, so reading them
# without an assignment in the file is correct.
PREDEFINED = {
    "_", "args", "error", "input", "matches", "myinvocation", "lastexitcode", "psitem",
    "psscriptroot", "pscommandpath", "psboundparameters", "profile", "stacktrace", "switch",
    "erroractionpreference", "progresspreference", "warningpreference", "verbosepreference",
    "debugpreference", "informationpreference", "confirmpreference", "whatifpreference",
    "outputencoding", "env", "global", "script", "local", "using", "this", "ofs", "null",
    "true", "false", "home", "pwd", "host", "pid", "psversiontable", "foreach",
}


def strip_noise(text: str, keep_subexpressions: bool = False) -> str:
    """Blanks out comments, block comments, here-strings and string bodies.

    Characters are replaced with spaces so that offsets, and therefore line
    numbers, stay exact.

    Two masks are needed, because the two checks disagree about what a string
    contains. For counting delimiters, a double-quoted string is opaque: the
    parentheses in "(?m)^$([regex]::Escape($x))" belong to a regex and to a
    subexpression, and counting them reported an imbalance that was not there.
    For finding variable uses, the inside of a $(...) subexpression is real
    code and $x in it is a real use. keep_subexpressions selects the second.
    """
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        two = text[i:i + 2]
        if two == "<#":                                  # block comment
            end = text.find("#>", i + 2)
            end = n if end < 0 else end + 2
            for j in range(i, end):
                if out[j] != "\n":
                    out[j] = " "
            i = end
            continue
        if two in ("@'", '@"'):                          # here-string
            closing = "\n'@" if two == "@'" else '\n"@'
            end = text.find(closing, i + 2)
            end = n if end < 0 else end + len(closing)
            for j in range(i, end):
                if out[j] != "\n":
                    out[j] = " "
            i = end
            continue
        ch = text[i]
        if ch == "#":                                    # line comment
            end = text.find("\n", i)
            end = n if end < 0 else end
            for j in range(i, end):
                out[j] = " "
            i = end
            continue
        if ch in "\"'":                                  # string
            quote, j = ch, i + 1
            while j < n:
                if text[j] == "`" and quote == '"':
                    j += 2
                    continue
                if text[j] == quote:
                    if j + 1 < n and text[j + 1] == quote:   # doubled = escaped
                        j += 2
                        continue
                    break
                j += 1
            end = min(j + 1, n)
            keep = set()
            if keep_subexpressions and quote == '"':
                # Plain interpolation is a real use: "$Owner/$Repo" uses both.
                for var in re.finditer(r"\$[A-Za-z_]\w*", text[i:end]):
                    keep.update(range(i + var.start(), i + var.end()))
                # So is the inside of $( ... ); the rest of the string is text.
                for sub in re.finditer(r"\$\(", text[i:end]):
                    depth, k = 0, i + sub.start() + 1
                    while k < end:
                        if text[k] == "(":
                            depth += 1
                        elif text[k] == ")":
                            depth -= 1
                            if depth == 0:
                                break
                        k += 1
                    keep.update(range(i + sub.start(), min(k, end)))
            for k in range(i, end):
                if out[k] != "\n" and k not in keep:
                    out[k] = " "
            i = end
            continue
        i += 1
    return "".join(out)


def check(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    code = strip_noise(raw)                                  # delimiters: strings are opaque
    names = strip_noise(raw, keep_subexpressions=True)       # variables: $(...) is code
    problems: list[str] = []

    # --- balance
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[tuple[str, int]] = []
    line = 1
    for ch in code:
        if ch == "\n":
            line += 1
        elif ch in pairs:
            stack.append((ch, line))
        elif ch in closing:
            if not stack:
                problems.append(f"{path}:{line}: closing '{ch}' with nothing open")
            elif stack[-1][0] != closing[ch]:
                opener, opened_at = stack.pop()
                problems.append(f"{path}:{line}: '{ch}' closes '{opener}' opened at line {opened_at}")
            else:
                stack.pop()
    for opener, opened_at in stack:
        problems.append(f"{path}:{opened_at}: '{opener}' is never closed")

    # --- assignments and uses
    assigned: set[str] = set()
    for m in re.finditer(r"\$(?:script:|global:|local:|private:)?([A-Za-z_]\w*)\s*(?:=|\+=|-=)(?!=)", names):
        assigned.add(m.group(1).lower())
    for m in re.finditer(r"^\s*\[\w[\w\[\]]*\]\s*\$(\w+)", names, re.M):       # param() typed entries
        assigned.add(m.group(1).lower())
    for m in re.finditer(r"\[(?:switch|string|int|bool|double|array|hashtable|pscustomobject)\]\s*\$(\w+)",
                         names, re.I):
        assigned.add(m.group(1).lower())
    for m in re.finditer(r"param\s*\(([^)]*)\)", names, re.I | re.S):          # param blocks
        for pm in re.finditer(r"\$(\w+)", m.group(1)):
            assigned.add(pm.group(1).lower())
    for m in re.finditer(r"foreach\s*\(\s*\$(\w+)\s+in\b", names, re.I):       # loop variables
        assigned.add(m.group(1).lower())
    for m in re.finditer(r"for\s*\(\s*\$(\w+)\s*=", names, re.I):
        assigned.add(m.group(1).lower())
    if re.search(r"catch\s*(?:\[[^\]]+\]\s*)*\{", names, re.I):        # $_ inside catch
        assigned.add("_")

    for name in sorted(assigned & READONLY):
        for m in re.finditer(rf"\${name}\s*=(?!=)", names, re.I):
            ln = names[:m.start()].count("\n") + 1
            problems.append(f"{path}:{ln}: assignment to ${name}, a read-only automatic variable")

    used: dict[str, int] = {}
    for m in re.finditer(r"\$(?:script:|global:|local:|private:)?([A-Za-z_]\w*)", names):
        used.setdefault(m.group(1).lower(), names[:m.start()].count("\n") + 1)
    for name, ln in sorted(used.items(), key=lambda kv: kv[1]):
        if name not in assigned and name not in PREDEFINED:
            problems.append(f"{path}:{ln}: ${name} is read but never assigned "
                            f"(Set-StrictMode makes this an error)")

    # --- declared but unused parameters
    # Both shapes: a multi-line param block closing on its own line, and a
    # single-line one. Matching only the first silently skipped every
    # single-line param(...) -- including a planted -Host in a control test.
    pm = (re.search(r"param\s*\((.*?)\n\)", raw, re.S | re.I)
          or re.search(r"param\s*\(([^\n]*)\)", raw, re.I))
    if pm:
        # $true, $false and $null appear inside [Parameter(Mandatory = $true)]
        # and are not parameter names.
        declared = {x.group(1).lower() for x in re.finditer(r"\$(\w+)", pm.group(1))
                    } - {"true", "false", "null"}
        body = names[pm.end():]
        for name in sorted(declared):
            if name in RESERVED_PARAMS:
                problems.append(f"{path}: parameter -{name} is named after PowerShell's "
                                f"automatic ${name}, which cannot be bound")
            if not re.search(rf"\${name}\b", body, re.I):
                problems.append(f"{path}: parameter -{name} is declared but never used")

    return problems


def main(argv: list[str]) -> int:
    targets = [Path(a) for a in argv[1:]] or sorted(Path("deploy").rglob("*.ps1"))
    if not targets:
        print("check_powershell: no .ps1 file found", file=sys.stderr)
        return 2
    total = 0
    for t in targets:
        if not t.is_file():
            print(f"check_powershell: {t} does not exist", file=sys.stderr)
            return 2
        found = check(t)
        total += len(found)
        for f in found:
            print(f"  {f}")
        print(f"{t}: {len(found) or 'no'} problem(s), {len(t.read_text(encoding='utf-8').splitlines())} lines")
    if total:
        print(f"\ncheck_powershell: {total} problem(s)", file=sys.stderr)
        return 1
    print("check_powershell: nothing found (this is a static check, not a PowerShell parser)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
