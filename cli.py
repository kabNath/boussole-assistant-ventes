"""Command line for Boussole.

Installed as `boussole`, so the usual operations are one command each instead
of a remembered combination of environment variables and module paths:

    boussole serve                 start the application
    boussole demo                  build the synthetic demonstration dataset
    boussole check                 report what the environment can and cannot do
    boussole isolation             run the shared-deployment isolation gate
    boussole evals --set dev       run an evaluation set
    boussole version               version and the resolved configuration

Every subcommand is a thin wrapper over the module that already does the work,
so there is one implementation of each thing and not two.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path

import paths

ROOT = Path(__file__).resolve().parent
__version__ = "0.1.0"


def _script(name: str) -> Path | None:
    """Locates one of the project's scripts, in a checkout or an installation.

    From a checkout the scripts sit next to this file. From an installation the
    modules are in site-packages and tools/ is under <prefix>/share/boussole,
    so a plain ROOT / name finds nothing -- which is what `boussole demo` did
    before paths.py was consulted here.
    """
    direct = ROOT / name
    if direct.is_file():
        return direct
    found = paths.asset(name)
    if found:
        return found
    return paths.asset(Path(name).name)


def _run_module(name: str, argv: list[str]) -> int:
    """Runs a script of this project as if it had been launched directly."""
    target = _script(name)
    if target is None:
        print(f"boussole: cannot find {name} in this installation.\n"
              f"Looked in: {', '.join(str(c) for c in paths.candidates(name))}", file=sys.stderr)
        return 2
    sys.argv = [str(target)] + argv
    sys.path.insert(0, str(ROOT))
    try:
        runpy.run_path(str(target), run_name="__main__")
        return 0
    except SystemExit as e:
        return int(e.code or 0)


def cmd_serve(args) -> int:
    import uvicorn

    os.environ.setdefault("SALES_DB", args.database or os.environ.get("SALES_DB", "sales.db"))
    if args.mode:
        os.environ["BOUSSOLE_MODE"] = args.mode
    if args.no_browser:
        os.environ["NO_BROWSER"] = "1"
    sys.path.insert(0, str(ROOT))
    import server

    server.configure_auth()
    print(f"Boussole {__version__}  mode={server.sharing.mode()}  database={os.environ['SALES_DB']}", flush=True)
    for w in server.sharing.warnings():
        print(f"WARNING: {w}", flush=True)
    uvicorn.run(server.app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def cmd_demo(args) -> int:
    """Builds the demonstration dataset, CSV and database, in one command.

    Loading the CSV is not a separate step the person should have to remember:
    a dataset that exists only as a CSV is not something the application can
    answer questions from.
    """
    rc = _run_module("tools/make_demo_dataset.py", ["--rebuild"] if args.rebuild else [])
    if rc != 0 or args.csv_only:
        return rc
    csv = Path("demo/demo_sales.csv")
    if not csv.is_file():
        print(f"boussole: {csv} was not produced; not loading a database.", file=sys.stderr)
        return 1
    return _run_module("load_data.py", [str(csv), "--db", "demo/demo_sales.db"])


def cmd_check(args) -> int:
    return _run_module("tools/check_environment.py", [])


def cmd_isolation(args) -> int:
    return _run_module("tools/check_isolation.py", [])


def cmd_evals(args) -> int:
    return _run_module("run_evals.py", ["--cases", args.cases] if args.cases else [])


def cmd_version(args) -> int:
    sys.path.insert(0, str(ROOT))
    import chatbot_core as cc
    import sharing

    print(f"Boussole {__version__}")
    print(f"  python      {sys.version.split()[0]}")
    print(f"  mode        {sharing.mode()}")
    print(f"  database    {cc.DB_PATH}")
    print(f"  model       {cc.MODEL}")
    print(f"  app storage {os.environ.get('APP_DB', 'app.db')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="boussole", description="Local-first AI business intelligence copilot.")
    p.add_argument("--version", action="version", version=f"Boussole {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="start the application")
    s.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1, this machine only)")
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    s.add_argument("--database", help="path to the sales database (default: $SALES_DB, else sales.db)")
    s.add_argument("--mode", choices=["local", "shared"], help="deployment mode (default: local)")
    s.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=cmd_serve)

    d = sub.add_parser("demo", help="build the synthetic demonstration dataset")
    d.add_argument("--rebuild", action="store_true", help="rebuild even if the dataset is already there")
    d.add_argument("--csv-only", action="store_true", help="write the CSV but do not load a database")
    d.set_defaults(func=cmd_demo)

    sub.add_parser("check", help="report what this environment can and cannot do").set_defaults(func=cmd_check)
    sub.add_parser("isolation", help="run the shared-deployment isolation gate").set_defaults(func=cmd_isolation)

    e = sub.add_parser("evals", help="run an evaluation set")
    e.add_argument("--cases", help="path to a case file (default: the one run_evals.py uses)")
    e.set_defaults(func=cmd_evals)

    sub.add_parser("version", help="version and resolved configuration").set_defaults(func=cmd_version)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
