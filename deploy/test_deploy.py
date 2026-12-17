#!/usr/bin/env python3
"""Static checks on the deployment manifests, runnable without a cluster.

These exist because of one defect that nothing else would have caught. The
Kubernetes manifests named `image: boussole:0.1.0` and passed
`args: [serving/server.py, --mode=sql, ...]`, while that image's ENTRYPOINT is
`["python", "cli.py", "serve", "--host", "0.0.0.0", "--no-browser"]`. Docker
appends args to the entrypoint, so the pod's command line would have been

    python cli.py serve --host 0.0.0.0 --no-browser serving/server.py --mode=sql ...

which starts the dashboard, ignores the trailing arguments, listens on 8000
instead of the 8080 the probes use, and holds the GPU the manifest reserved.
Every YAML file was valid. `kubectl apply` would have succeeded. The pod would
have failed its readiness probe with no indication why.

A cluster is not needed to see any of that -- only the manifests and the
Dockerfiles beside each other. Run this in CI:

    python deploy/test_deploy.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"

checks = 0
fails: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global checks
    checks += 1
    if condition:
        print(f"  ok   {name}")
    else:
        fails.append(f"{name}{(' -- ' + detail) if detail else ''}")
        print(f"  FAIL {name}" + (f" -- {detail}" if detail else ""))


def dockerfile_entrypoint(path: Path) -> list[str]:
    """The ENTRYPOINT as a list, or [] when it is absent."""
    for line in reversed(path.read_text(encoding="utf-8").splitlines()):
        if line.startswith("ENTRYPOINT"):
            body = line[len("ENTRYPOINT"):].strip()
            if body.startswith("["):
                return json.loads(body)
            return body.split()
    return []


def load_yaml(path: Path):
    try:
        import yaml
    except ImportError:
        return None
    return list(yaml.safe_load_all(path.read_text(encoding="utf-8")))


def containers_of(docs) -> list[tuple[str, dict]]:
    out = []
    for doc in docs or []:
        if not isinstance(doc, dict):
            continue
        spec = (((doc.get("spec") or {}).get("template") or {}).get("spec") or {})
        for c in spec.get("containers") or []:
            out.append((doc.get("metadata", {}).get("name", "?"), c))
    return out


def main() -> int:
    app_df = DEPLOY / "docker" / "Dockerfile"
    srv_df = DEPLOY / "docker" / "Dockerfile.serving"

    print("The two images are distinct and do distinct things")
    check("a serving Dockerfile exists", srv_df.is_file(),
          "the model server and the dashboard cannot share one image")
    if not srv_df.is_file():
        return 1
    app_ep, srv_ep = dockerfile_entrypoint(app_df), dockerfile_entrypoint(srv_df)
    check("the application image runs the application",
          "cli.py" in " ".join(app_ep), f"ENTRYPOINT {app_ep}")
    check("the serving image's ENTRYPOINT is the interpreter alone",
          srv_ep == ["python"],
          f"ENTRYPOINT {srv_ep}: manifest args must BE the command line, not extend one")
    srv_text = srv_df.read_text(encoding="utf-8")
    check("the serving image installs torch", "torch==" in srv_text)
    check("the serving image installs transformers and peft",
          "transformers==" in srv_text and "peft==" in srv_text)
    check("and pins them", len(re.findall(r"(torch|transformers|peft)==\d", srv_text)) >= 3,
          "an unpinned peft changes how an adapter loads, so it changes the served model")
    check("the serving image has a CUDA runtime", "nvidia/cuda" in srv_text,
          "a slim Python base runs on the CPU while holding a GPU reservation")
    app_text = app_df.read_text(encoding="utf-8")
    check("the application image does NOT carry torch", "torch==" not in app_text,
          "several GB of weights-adjacent dependencies in the dashboard image")

    print("\nHealth checks ask a question a health check can answer")
    # The HEALTHCHECK directive only. The first version of this check scanned
    # the whole file and failed on the comment that explains the change, which
    # is a test asserting that a file may not discuss its own history.
    def healthcheck_body(text: str) -> str:
        out, taking = [], False
        for line in text.splitlines():
            if line.startswith("HEALTHCHECK"):
                taking = True
            if taking:
                out.append(line)
                if not line.rstrip().endswith("\\"):
                    break
        return "\n".join(out)

    app_hc, srv_hc = healthcheck_body(app_text), healthcheck_body(srv_text)
    check("the application's health check probes /ready, not /api/status",
          "/ready" in app_hc and "/api/status" not in app_hc,
          "/api/status was measured at 2.531 s against a 4 s timeout")
    check("the serving image's health check probes /health", "/health" in srv_hc)

    print("\nKubernetes points at the serving image, with usable arguments")
    docs = load_yaml(DEPLOY / "k8s" / "serving.yaml")
    if docs is None:
        print("  (pyyaml is absent, so the manifests were not parsed)")
    else:
        cs = containers_of(docs)
        check("the manifests declare at least one container", bool(cs))
        for name, c in cs:
            img = c.get("image", "")
            args = c.get("args") or []
            gpu = ((c.get("resources") or {}).get("limits") or {}).get("nvidia.com/gpu")
            runs_server = any("serving/server.py" in str(a) for a in args)
            if runs_server:
                check(f"{name}: runs the serving image",
                      img.startswith("boussole-serving:"),
                      f"image {img!r} with args naming serving/server.py")
                check(f"{name}: no stale entrypoint would swallow its args",
                      srv_ep == ["python"])
                ports = [p.get("containerPort") for p in (c.get("ports") or [])]
                port_arg = next((str(a).split("=")[-1] for a in args
                                 if str(a).startswith("--port")), None)
                check(f"{name}: the served port is the declared port",
                      port_arg is not None and int(port_arg) in ports,
                      f"--port={port_arg} against containerPort {ports}")
            if gpu:
                check(f"{name}: a GPU reservation goes to an image that can use one",
                      img.startswith("boussole-serving:"),
                      f"{img!r} reserves {gpu} GPU")

        print("\nProbes name endpoints the server actually serves")
        served = set(re.findall(r'self\.path == "(/[a-z0-9./_]*)"',
                                (ROOT / "serving" / "server.py").read_text(encoding="utf-8")))
        served |= set(re.findall(r'elif self\.path == "(/[a-z0-9./_]*)"',
                                 (ROOT / "serving" / "server.py").read_text(encoding="utf-8")))
        for name, c in cs:
            if not any("serving/server.py" in str(a) for a in (c.get("args") or [])):
                continue
            for probe in ("livenessProbe", "readinessProbe", "startupProbe"):
                p = (c.get(probe) or {}).get("httpGet") or {}
                if p.get("path"):
                    check(f"{name}: {probe} {p['path']} is served",
                          p["path"] in served, f"server.py serves {sorted(served)}")

        print("\nPrometheus scrapes a path that speaks Prometheus")
        for doc in docs:
            ann = ((((doc or {}).get("spec") or {}).get("template") or {})
                   .get("metadata") or {}).get("annotations") or {}
            if ann.get("prometheus.io/path"):
                check(f"{doc['metadata']['name']}: scrape path is /metrics",
                      ann["prometheus.io/path"] == "/metrics",
                      "/metrics.json serves JSON, which a scrape parses as nothing")

    print("\nHelm agrees with the manifests")
    vals = load_yaml(DEPLOY / "helm" / "boussole" / "values.yaml")
    if vals and isinstance(vals[0], dict):
        repo = ((vals[0].get("image") or {}).get("repository") or "")
        tpl = (DEPLOY / "helm" / "boussole" / "templates" / "deployment.yaml").read_text(encoding="utf-8")
        if "serving/server.py" in tpl:
            check("the chart's default image is the serving image",
                  repo == "boussole-serving",
                  f"repository {repo!r} while the template runs serving/server.py")

    print("\nCompose can bring up both, and does not start the GPU one by accident")
    comp = load_yaml(DEPLOY / "docker" / "compose.yaml")
    if comp and isinstance(comp[0], dict):
        svcs = comp[0].get("services") or {}
        check("a serving service exists", "serving" in svcs)
        if "serving" in svcs:
            check("it is behind a profile", bool(svcs["serving"].get("profiles")),
                  "a machine with no GPU would try to start it on `compose up`")
            check("it mounts the model volume read-only",
                  any(str(v).endswith(":ro") for v in (svcs["serving"].get("volumes") or [])),
                  "the server must never write to the model volume")

    print(f"\ntest_deploy: {checks - len(fails)}/{checks} checks pass")
    if fails:
        print(f"\n{len(fails)} failure(s):", file=sys.stderr)
        for f in fails:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("test_deploy: the manifests and the images agree. Nothing here was deployed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
