#!/usr/bin/env python3
"""Check that two Enhance checkpoints give the same output, byte for byte.

TASK-214 AC #3: the text-only repack (scripts/repack_enhance.py) must load in
the Enhance engine Mynah ships and, with greedy decoding on a fixed prompt set,
return exactly what the original checkpoint returns.

Each checkpoint is served in turn by the real engine process
(``<python> -m mynah._llm_serve``, the hub offline, as the supervisor starts
it) and sent every prompt in ``scripts/data/enhance_parity_prompts.json`` over
``/v1/chat/completions`` with ``temperature`` 0, in the same order. The
original is served twice: if two runs of the SAME weights differed, a match
between different weights would prove nothing. Then, in one process, both are
loaded with ``mlx_lm.load`` and every parameter array is compared exactly.

    python scripts/enhance_parity.py \\
        --python /usr/local/mynah/python/bin/python3 \\
        --candidate-hf-home ~/.cache/mynah-enhance-repack/hf-home \\
        --out ~/.cache/mynah-enhance-repack/parity

``--python`` is the interpreter of the backend under test (default: this one);
pass the installed backend's to test what is shipped. Exit status 0 only when
everything matches. Writes responses and a summary under ``--out``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from mynah.models.registry import QWEN35_SOURCE, QWEN35_TEXT_REPO  # noqa: E402

PROMPTS = HERE / "data" / "enhance_parity_prompts.json"
LOAD_TIMEOUT_S = 300.0

_PARAMS_CHILD = r"""
import hashlib, json, sys
import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
model, _ = load(sys.argv[1])
params = dict(tree_flatten(model.parameters()))
def digest(arr):
    # numpy has no bfloat16: hash those through their raw 16-bit pattern.
    raw = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    head = (str(arr.dtype) + str(tuple(arr.shape))).encode()
    return hashlib.sha256(head + np.array(raw).tobytes()).hexdigest()
print("MYNAH_PARAMS " + json.dumps({n: digest(params[n]) for n in sorted(params)}))
"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _opener():
    # Loopback only: never through a system or env proxy.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _wait_ready(port: int, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"engine exited with status {proc.returncode} before serving")
        try:
            with _opener().open(url, timeout=3) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError("engine did not start serving in time")


def _ask(port: int, repo: str, systems: dict, item: dict) -> dict:
    messages = []
    if item.get("system"):
        messages.append({"role": "system", "content": systems[item["system"]]})
    messages.append({"role": "user", "content": item["user"]})
    body = {"model": repo, "temperature": 0, "max_tokens": item.get("max_tokens", 128),
            "messages": messages}
    if not item.get("thinking"):
        # What the app sends on every request.
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with _opener().open(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    return {"content": msg.get("content"), "reasoning": msg.get("reasoning"),
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage")}


def serve_and_ask(python: str, repo: str, hf_home: str | None, prompts: dict,
                  log_path: Path) -> list[dict]:
    """Serve `repo` with the real engine wrapper and return its answers."""
    port = _free_port()
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if hf_home:
        env["HF_HOME"] = hf_home
    cmd = [python, "-m", "mynah._llm_serve", "--model", repo,
           "--host", "127.0.0.1", "--port", str(port)]
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
        try:
            _wait_ready(port, proc)
            out = []
            for i, item in enumerate(prompts["prompts"]):
                out.append(_ask(port, repo, prompts["systems"], item))
                print(f"    {i + 1}/{len(prompts['prompts'])}", end="\r", flush=True)
            print()
            return out
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)


def param_digests(python: str, repo: str, hf_home: str | None) -> dict[str, str]:
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if hf_home:
        env["HF_HOME"] = hf_home
    res = subprocess.run([python, "-c", _PARAMS_CHILD, repo], env=env,
                         capture_output=True, text=True, timeout=900)
    for line in res.stdout.splitlines():
        if line.startswith("MYNAH_PARAMS "):
            return json.loads(line[len("MYNAH_PARAMS "):])
    raise RuntimeError(f"could not load {repo}: {res.stderr.strip()[-800:]}")


def _blob(answers: list[dict]) -> bytes:
    return json.dumps(answers, ensure_ascii=False, sort_keys=True).encode("utf-8")


def compare(a: list[dict], b: list[dict]) -> list[int]:
    """Positions where the generated bytes differ (content, reasoning, finish
    reason and token counts)."""
    return [i for i, (x, y) in enumerate(zip(a, b)) if _blob([x]) != _blob([y])] + (
        list(range(min(len(a), len(b)), max(len(a), len(b)))))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--original", default=QWEN35_SOURCE)
    ap.add_argument("--original-hf-home", default="",
                    help="HF_HOME holding the original (default: the environment's)")
    ap.add_argument("--candidate", default=QWEN35_TEXT_REPO)
    ap.add_argument("--candidate-hf-home", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-params", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(PROMPTS.read_text(encoding="utf-8"))
    n = len(prompts["prompts"])
    cand_home = str(Path(args.candidate_hf_home).expanduser())
    orig_home = str(Path(args.original_hf_home).expanduser()) if args.original_hf_home else None
    versions = subprocess.run(
        [args.python, "-c",
         "import mlx_lm, mlx.core as mx, mynah; print(mynah.__version__, mlx_lm.__version__, mx.__version__)"],
        capture_output=True, text=True).stdout.split()

    runs = {}
    for label, repo, home in (("original-1", args.original, orig_home),
                              ("original-2", args.original, orig_home),
                              ("candidate", args.candidate, cand_home)):
        print(f"==> {label}: {repo}")
        runs[label] = serve_and_ask(args.python, repo, home, prompts, out / f"{label}.log")
        (out / f"{label}.json").write_text(
            json.dumps(runs[label], ensure_ascii=False, indent=1), encoding="utf-8")

    unstable = compare(runs["original-1"], runs["original-2"])
    differs = compare(runs["original-1"], runs["candidate"])
    empty = [i for i, a in enumerate(runs["original-1"])
             if not (a.get("content") or a.get("reasoning"))]
    tokens = sum((a.get("usage") or {}).get("completion_tokens", 0)
                 for a in runs["original-1"])

    params: dict = {"checked": False}
    if not args.skip_params:
        print("==> comparing loaded parameters")
        pa = param_digests(args.python, args.original, orig_home)
        pb = param_digests(args.python, args.candidate, cand_home)
        params = {"checked": True, "arrays_original": len(pa), "arrays_candidate": len(pb),
                  "same_names": sorted(pa) == sorted(pb),
                  "differing": sorted(k for k in pa if pb.get(k) != pa[k])[:10]}

    ok = (not unstable and not differs and not empty
          and (not params["checked"] or (params["same_names"] and not params["differing"])))
    summary = {
        "ok": ok, "prompts": n, "completion_tokens_per_run": tokens,
        "python": args.python,
        "versions": dict(zip(("mynah", "mlx_lm", "mlx"), versions)),
        "original": args.original, "candidate": args.candidate,
        "original_repeat_differs_at": unstable,
        "candidate_differs_at": differs,
        "empty_answers_at": empty,
        "sha256_original": hashlib.sha256(_blob(runs["original-1"])).hexdigest(),
        "sha256_original_repeat": hashlib.sha256(_blob(runs["original-2"])).hexdigest(),
        "sha256_candidate": hashlib.sha256(_blob(runs["candidate"])).hexdigest(),
        "loaded_parameters": params,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if unstable:
        print("FAIL: the original is not repeatable on its own; no conclusion", file=sys.stderr)
    if differs:
        print(f"FAIL: the candidate differs at prompts {differs}", file=sys.stderr)
    if empty:
        print(f"FAIL: empty answers at prompts {empty}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
