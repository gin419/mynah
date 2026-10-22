"""Diarizing meeting endpoint — OpenAI-compatible /v1/audio/transcriptions that
returns the transcript WITH speaker labels inlined in the text.

Why: the OpenAI transcription format has no speaker field, and MacWhisper only runs
its own diarization for local models — so a plain custom provider yields no speakers.
This endpoint diarizes server-side (Qwen3-ASR for text + pyannote for who-spoke-when,
merged in-process via mlx_qwen3_asr's Session.transcribe(diarize=True)) and inlines
"〔发言人N〕" labels into the returned text, so MacWhisper (pointed here) shows
Qwen3 accuracy + speaker attribution. Diarization adds time, so this is a separate
"meeting" endpoint, distinct from the fast dictation engine.

Routes + app are defined at MODULE level (not in a closure): with
`from __future__ import annotations`, FastAPI resolves annotations via the module
globals, so `Request` etc. must be importable at module scope.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

STATE: dict = {
    "session": None, "model": "Qwen/Qwen3-ASR-1.7B", "dtype": "float16",
    "lock": None, "api_keys": set(),
}


# --------------------------------------------------------------------------- helpers
def _watch_parent() -> None:
    while True:
        time.sleep(3)
        if os.getppid() == 1:
            os._exit(0)


def _warmup_wav() -> Path | None:
    try:
        with resources.as_file(resources.files("mynah") / "data" / "warmup_1s.wav") as p:
            return Path(p) if Path(p).exists() else None
    except (FileNotFoundError, ModuleNotFoundError):
        return None


def _ensure_tokens() -> None:
    try:
        from .models import resolve_token
        tok = resolve_token(None)
    except Exception:
        tok = None
    if not tok:
        p = Path.home() / ".cache" / "huggingface" / "token"
        tok = p.read_text(encoding="utf-8").strip() if p.exists() else None
    if tok:
        os.environ.setdefault("PYANNOTE_AUTH_TOKEN", tok)
        os.environ.setdefault("HF_TOKEN", tok)


_SPK_CACHE: dict[str, str] = {}


def _pretty_speaker(label: str) -> str:
    """SPEAKER_00 -> 发言人1, SPEAKER_01 -> 发言人2, ... (stable per label)."""
    if label in _SPK_CACHE:
        return _SPK_CACHE[label]
    n = None
    if label and "_" in label:
        tail = label.rsplit("_", 1)[-1]
        if tail.isdigit():
            n = int(tail) + 1
    pretty = f"发言人{n}" if n is not None else (label or "发言人?")
    _SPK_CACHE[label] = pretty
    return pretty


# The diarize+timestamp aligner emits char/word-spaced text ("始 开 始"); collapse
# whitespace between CJK chars so it reads naturally, while keeping latin word spaces.
_CJK = r"㐀-䶿一-鿿豈-﫿　-〿＀-￯"
_CJK_SPACE = re.compile(rf"(?<=[{_CJK}])[ \t　]+(?=[{_CJK}])")  # spaces only, keep newlines


def _despace_cjk(text: str) -> str:
    return _CJK_SPACE.sub("", text)


def _labeled_text(result) -> str:
    segs = getattr(result, "speaker_segments", None) or []
    if not segs:
        return result.text
    lines, last = [], None
    for s in segs:
        spk = _pretty_speaker(s.get("speaker", ""))
        txt = (s.get("text") or "").strip()
        if not txt:
            continue
        if spk != last:
            lines.append(f"〔{spk}〕 {txt}")
            last = spk
        else:
            lines[-1] += (" " + txt)
    return _despace_cjk("\n".join(lines)) if lines else result.text


def _ts(seconds: float, sep: str) -> str:
    seconds = max(0.0, float(seconds or 0))
    h = int(seconds // 3600); m = int((seconds % 3600) // 60)
    s = int(seconds % 60); ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _to_subtitles(segs: list, fmt: str) -> str:
    sep = "," if fmt == "srt" else "."
    out = ["WEBVTT\n"] if fmt == "vtt" else []
    for i, s in enumerate(segs, 1):
        spk = _pretty_speaker(s.get("speaker", "")) if s.get("speaker") else ""
        label = f"〔{spk}〕 " if spk else ""
        if fmt == "srt":
            out.append(str(i))
        out.append(f"{_ts(s.get('start', 0), sep)} --> {_ts(s.get('end', 0), sep)}")
        out.append(f"{label}{(s.get('text') or '').strip()}\n")
    return "\n".join(out)


def _check_auth(authorization: str | None) -> None:
    if not STATE["api_keys"]:
        return
    tok = (authorization or "").removeprefix("Bearer ").strip()
    if tok not in STATE["api_keys"]:
        raise HTTPException(status_code=401, detail="invalid api key")


def _run(path: str, context: str, diarize: bool = True):
    if diarize:
        return STATE["session"].transcribe(
            path, diarize=True, return_timestamps=True, context=context or ""
        )
    # Plain accurate ASR on the same warm model — no pyannote dependency, no
    # per-request diarization cost. Mynah.app sends `diarize=false` for
    # dictation clips routed to the 1.7B (and Sharpen), where speaker labels
    # would pollute text landing at the cursor; third-party clients that omit
    # the field keep the labeled meeting behavior unchanged.
    return STATE["session"].transcribe(path, context=context or "")


# --------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    import mlx.core as mx
    from mlx_qwen3_asr.session import Session

    _ensure_tokens()
    from .diarize_device import install as _diarize_on_gpu
    _diarize_on_gpu()  # pyannote on MPS (TASK-176); before the first diarize call
    from .silence_guard import install as _silence_guard
    _silence_guard()  # no context-hint text out of silent chunks (TASK-177)
    dt = {"float16": mx.float16, "float32": mx.float32, "bfloat16": mx.bfloat16}.get(
        STATE["dtype"], mx.float16)
    print(f"[mynah.diarize] loading {STATE['model']} (dtype={STATE['dtype']})...", flush=True)
    STATE["session"] = Session(STATE["model"], dtype=dt)
    STATE["lock"] = asyncio.Lock()
    wav = _warmup_wav()
    if wav:
        try:
            STATE["session"].transcribe(str(wav))  # main-thread ASR warmup (MLX streams)
            print("[mynah.diarize] ASR warmup complete", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[mynah.diarize] warmup note: {exc}", flush=True)
    yield


app = FastAPI(title="mynah-diarize", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok", "ready": STATE["session"] is not None}


@app.get("/v1/models")
async def models(request: Request):
    _check_auth(request.headers.get("authorization"))
    return {"object": "list", "data": [{"id": STATE["model"], "object": "model", "owned_by": "mynah"}]}


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request):
    _check_auth(request.headers.get("authorization"))
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        raise HTTPException(status_code=400, detail="missing 'file' field")
    prompt = str(form.get("prompt") or "")
    response_format = str(form.get("response_format") or "json")
    # Optional opt-out (default stays diarizing for MacWhisper et al.):
    # `diarize=false` serves plain accurate ASR — see _run.
    want_diarize = str(form.get("diarize") or "true").strip().lower() not in ("false", "0", "no")
    suffix = Path(getattr(upload, "filename", None) or "audio").suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(await upload.read())
        tmp.flush()
        tmp.close()
        async with STATE["lock"]:
            result = await asyncio.to_thread(_run, tmp.name, prompt, want_diarize)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    text = _labeled_text(result)
    spk = getattr(result, "speaker_segments", None) or []
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format in ("srt", "vtt"):
        return PlainTextResponse(_to_subtitles(spk or (result.segments or []), response_format))

    # Build segments with the speaker label embedded IN the text at each turn boundary,
    # because MacWhisper rebuilds its transcript from segments[].text (ignoring a separate
    # speaker field and our top-level text). Label only when the speaker changes.
    seg_out, last = [], None
    for s in spk:
        spkname = _pretty_speaker(s.get("speaker", ""))
        t = _despace_cjk((s.get("text") or "").strip())
        if not t:
            continue
        label = f"〔{spkname}〕" if spkname != last else ""
        last = spkname
        seg_out.append({
            "start": s.get("start"), "end": s.get("end"),
            "text": f"{label}{t}", "speaker": spkname,
        })
    return JSONResponse({
        "task": "transcribe",
        "language": result.language,
        "text": text,
        "segments": seg_out,
    })


_NO_KEY_ERROR = (
    "refusing to start without an --api-key.\n"
    "An engine with an empty key set does not mean 'auth disabled' — it rejects\n"
    "EVERY request (401 without a header, 403 with any key) while still binding\n"
    "its port and answering health checks, so its supervisor sees a 'started'\n"
    "engine that is 100% unusable. That is exactly how 2026-08-18 stayed broken\n"
    "for 39 hours. Fix [server].api_key in ~/.mynah/config.toml (or run\n"
    "`mynah rotate-key`) and restart the service."
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mynah.diarize_serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--api-key", dest="api_key", default="")
    p.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    p.add_argument("--dtype", default="float16")
    args = p.parse_args(argv)

    # Same class of defect as _engine_serve, with the failure mode INVERTED and
    # therefore worse: `_check_auth` returns early on an empty key set, so a
    # keyless meeting engine served every request to anyone who could reach the
    # port. Either way an empty key is never what the operator meant.
    if not args.api_key.strip():
        raise SystemExit(f"mynah.diarize_serve: {_NO_KEY_ERROR}")

    STATE["model"] = args.model
    STATE["dtype"] = args.dtype
    STATE["api_keys"] = {args.api_key}

    import uvicorn
    threading.Thread(target=_watch_parent, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
