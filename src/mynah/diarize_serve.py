"""Diarizing meeting endpoint — OpenAI-compatible /v1/audio/transcriptions that
returns the transcript WITH speaker labels inlined in the text.

Why: the OpenAI transcription format has no speaker field, and MacWhisper only runs
its own diarization for local models — so a plain custom provider yields no speakers.
This endpoint diarizes server-side (Qwen3-ASR for text + pyannote for who-spoke-when,
merged in-process via mlx_qwen3_asr's Session.transcribe(diarize=True)) and inlines
"〔发言人N〕" labels into the returned text, so MacWhisper (pointed here) shows
Qwen3 accuracy + speaker attribution. Diarization adds time, so this is a separate
"meeting" endpoint, distinct from the fast dictation engine.

The same engine serves Accurate dictation and Listen again (`diarize=false`,
Vocabulary as `prompt`) and, with `mode=recording`, TASK-182.04's recording
pipeline: punctuated sentences with times and speakers, never a hint, cancellable
through POST /v1/recordings/{request_id}/cancel (see the recordings section).

Routes + app are defined at MODULE level (not in a closure): with
`from __future__ import annotations`, FastAPI resolves annotations via the module
globals, so `Request` etc. must be importable at module scope.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import os
import re
import sys
import tempfile
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import engine_key
from . import recording_pipeline as rp

STATE: dict = {
    # "model" is set by main(): the --model the supervisor passes, else what
    # the registry's Accurate model serves on this Mac (TASK-210).
    "session": None, "model": None, "dtype": "float16",
    "lock": None, "api_keys": set(),
    # Recording mode (TASK-182.07): the pipeline on the loaded session, built on
    # the first recording; and every recording queued or running, by request id.
    "recording": None, "jobs": {},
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
    """Every route but /health needs a key from STATE["api_keys"].

    An empty key set is a closed door: it rejects every request, the same as the
    ASR engine (TASK-068). It used to read as "auth disabled", so a meeting
    engine that ever ran without a key would have served anyone who reached the
    port. main() refuses to start keyless; this is the second lock, for any path
    that builds the app without going through main(). A blank token never
    matches, even if a blank key ever got into the set.
    """
    keys = STATE["api_keys"]
    tok = (authorization or "").removeprefix("Bearer ").strip()
    if not keys or not tok or tok not in keys:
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


# --------------------------------------------------------------------------- recordings
# TASK-182.07: `mode=recording` on /v1/audio/transcriptions runs TASK-182.04's
# pipeline (punctuated sentences with times and speakers) on the engine's loaded
# model, under the same lock as dictation and the diarized default.
#
# Form fields: file, mode=recording, request_id (the app picks it, so it can name
# the request to POST /v1/recordings/{request_id}/cancel before any answer
# comes back; generated when absent), language (absent / "auto" = detect),
# min_speakers, max_speakers. A `prompt` is dropped: recordings never take a hint
# (SPEC decision 2, the 29:42 hallucination), and the pipeline has no parameter
# that could carry one. response_format and diarize are ignored (always JSON).
#
# Errors are typed: {"error": {"type", "message", ...}}.
#   400 invalid_request       (names `field` and `value`)
#   409 duplicate_request_id  (that id is already queued or running)
#   422 recording_unavailable (RecordingUnavailable: e.g. Japanese on this install)
#   499 cancelled             (a cancel, or the client went away; the engine is
#                              free again when this is sent)
RECORDING_MODE = "recording"
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_AUTO_LANGUAGE = frozenset({"", "auto", "detect"})
MAX_SPEAKERS_LIMIT = 50  # the app asks for at most 20 ("More than 10" -> 10-20)
STATUS_CANCELLED = 499   # "client closed request": Google's HTTP code for CANCELLED
DISCONNECT_POLL_SEC = 1.0


def _log(msg: str) -> None:
    print(f"[mynah.diarize] {msg}", file=sys.stderr, flush=True)


@dataclass
class _Job:
    """One recording request, queued or running."""
    request_id: str
    stage: str = "queued"  # queued -> listening -> speakers
    cancel: threading.Event = field(default_factory=threading.Event)  # read by the worker
    stopped: asyncio.Event = field(default_factory=asyncio.Event)     # wakes a queued wait

    def request_cancel(self) -> None:  # event loop only
        self.cancel.set()
        self.stopped.set()


@dataclass(frozen=True)
class _RecordingParams:
    request_id: str
    language: str | None
    min_speakers: int
    max_speakers: int


class _BadField(ValueError):
    def __init__(self, name: str, value, message: str):
        super().__init__(message)
        self.field, self.value = name, value


def _error(status: int, kind: str, message: str, **extra) -> JSONResponse:
    return JSONResponse({"error": {"type": kind, "message": message, **extra}},
                        status_code=status)


def _int_field(form, name: str, default: int) -> int:
    raw = form.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        raise _BadField(name, str(raw),
                        f"{name} must be a whole number. Got {name}={raw!s}.") from None


def _language_known(language: str) -> bool:
    try:
        from mlx_qwen3_asr.tokenizer import language_is_known
    except ImportError:  # no engine to ask: let upstream decide (it warns, never fails)
        return True
    return language_is_known(language)


def _recording_params(form) -> _RecordingParams:
    rid = str(form.get("request_id") or "").strip() or uuid.uuid4().hex
    if not _REQUEST_ID.match(rid):
        raise _BadField("request_id", rid,
                        "request_id must be 1-128 letters, digits or . _ : - "
                        f"Got request_id={rid!r}.")
    raw_lang = str(form.get("language") or "").strip()
    language = None if raw_lang.lower() in _AUTO_LANGUAGE else raw_lang
    if language is not None and not _language_known(language):
        raise _BadField("language", language,
                        f"language is not one the engine knows. Got language={language!r}.")
    lo = _int_field(form, "min_speakers", 1)
    hi = _int_field(form, "max_speakers", 8)
    hi_sent = bool(str(form.get("max_speakers") or "").strip())
    try:
        rp.speaker_config(lo, hi)  # upstream's validation; the message names both values
    except ValueError as exc:
        # Name a count the client sent: min_speakers=9 alone is over the default
        # max of 8, and the fault is the 9, not a max_speakers it never sent.
        name = "min_speakers" if lo < 1 or (lo > hi and not hi_sent) else "max_speakers"
        raise _BadField(name, lo if name == "min_speakers" else hi, str(exc)) from None
    if hi > MAX_SPEAKERS_LIMIT:
        raise _BadField("max_speakers", hi, f"max_speakers must be at most "
                        f"{MAX_SPEAKERS_LIMIT}. Got max_speakers={hi}.")
    return _RecordingParams(rid, language, lo, hi)


def _mx_dtype():
    import mlx.core as mx
    return {"float16": mx.float16, "float32": mx.float32, "bfloat16": mx.bfloat16}.get(
        STATE["dtype"], mx.float16)


def _recording_pipeline() -> rp.RecordingPipeline:
    """The pipeline on the engine's loaded session: no second copy of the 1.7B.
    The aligner is built on the first recording and loads its weights on its
    first chunk (as upstream's own timestamp path does), then stays for the
    engine's life, so a dictation-only engine never holds it."""
    if STATE["recording"] is None:
        from mlx_qwen3_asr.forced_aligner import ForcedAligner

        STATE["recording"] = rp.RecordingPipeline(
            STATE["session"],
            ForcedAligner(model_path=rp.DEFAULT_ALIGNER, dtype=_mx_dtype(), backend="mlx"))
    return STATE["recording"]


def _release_memory() -> None:
    """After a recording, hand the cached GPU buffers back (MLX's, and torch's
    from pyannote on MPS): a run peaks around 17 GB of footprint on two hours,
    and the engine keeps running for dictation afterwards."""
    gc.collect()
    try:
        import mlx.core as mx
        clear = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
        if clear is not None:
            clear()
    except Exception:  # noqa: BLE001 — best effort only
        pass
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _run_recording(path: str, params: _RecordingParams, job: _Job) -> rp.RecordingResult:
    pipe = _recording_pipeline()

    def progress(ev: dict) -> None:
        if ev.get("event") == "speakers_started":
            job.stage = "speakers"

    t0 = time.monotonic()
    try:
        res = pipe.run(path, language=params.language, min_speakers=params.min_speakers,
                       max_speakers=params.max_speakers, cancel=job.cancel,
                       on_progress=progress)
    finally:
        _release_memory()
    # Stats stay in the log (diagnostics, not contract).
    _log(f"recording {params.request_id}: {len(res.segments)} segments, "
         f"{res.duration_sec:.0f} s audio in {time.monotonic() - t0:.1f} s, "
         f"speakers={res.speakers} ({res.speakers_note or 'ok'}), stats={res.stats}")
    return res


def _recording_json(res: rp.RecordingResult, request_id: str) -> dict:
    segments = [{"start": s.start, "end": s.end, "speaker": s.speaker, "text": s.text}
                for s in res.segments]
    joiner = "" if (res.language or "").lower() in rp.CJK_LANGS else " "
    return {
        "task": "transcribe",
        "mode": RECORDING_MODE,
        "request_id": request_id,
        "language": res.language,
        "duration": res.duration_sec,
        "speakers": res.speakers,
        # Why speakers is false, as a stable code (rp.NOTE_*), or null.
        "speakers_note": res.speakers_note,
        "text": joiner.join(s["text"] for s in segments),
        "segments": segments,
    }


async def _save_upload(upload) -> str:
    suffix = Path(getattr(upload, "filename", None) or "audio").suffix or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        while chunk := await upload.read(1 << 20):  # a 2-hour wav is ~230 MB
            tmp.write(chunk)
    except BaseException:
        tmp.close()
        os.unlink(tmp.name)
        raise
    tmp.close()
    return tmp.name


async def _wait_turn(job: _Job) -> None:
    """Take the engine lock, unless the job is cancelled while it waits."""
    lock = STATE["lock"]
    acquire = asyncio.ensure_future(lock.acquire())
    stopped = asyncio.ensure_future(job.stopped.wait())
    try:
        await asyncio.wait({acquire, stopped}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:  # this handler itself was cancelled: never leave the lock held
        if acquire.done() and not acquire.cancelled():
            lock.release()
        else:
            acquire.cancel()  # a cancelled Lock.acquire never ends up holding it
        raise
    finally:
        stopped.cancel()
    if acquire.done() and not acquire.cancelled():
        if job.cancel.is_set():
            lock.release()
            raise rp.Cancelled("cancelled before it started")
        return
    acquire.cancel()
    try:
        await acquire
    except asyncio.CancelledError:
        pass
    else:  # granted in the same instant: give it back
        lock.release()
    raise rp.Cancelled("cancelled while waiting its turn")


async def _cancel_on_disconnect(request: Request, job: _Job) -> None:
    """A client that goes away (the app quit, or gave up) cancels its recording:
    nobody is left to read the answer, and the engine would stay busy for it."""
    try:
        while not job.cancel.is_set():
            if await request.is_disconnected():
                _log(f"recording {job.request_id}: client went away; cancelling")
                job.request_cancel()
                return
            await asyncio.sleep(DISCONNECT_POLL_SEC)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — the watcher must never fail a request
        _log(f"recording {job.request_id}: disconnect watch stopped ({exc!r})")


async def _recording(request: Request, form, upload) -> JSONResponse:
    try:
        params = _recording_params(form)
    except _BadField as exc:
        return _error(400, "invalid_request", str(exc), field=exc.field, value=exc.value)
    if str(form.get("prompt") or "").strip():
        _log("recording: dropped the prompt it was sent; recordings never take hints")
    rid = params.request_id
    if rid in STATE["jobs"]:
        return _error(409, "duplicate_request_id",
                      f"a recording with request_id={rid!r} is already queued or running.",
                      request_id=rid)
    job = _Job(rid)
    STATE["jobs"][rid] = job
    path = None
    watcher = None
    try:
        # A missing aligner answers now, not after the upload and a wait behind
        # another recording (run() checks again: it may be deleted meanwhile).
        _recording_pipeline().require_aligner()
        path = await _save_upload(upload)
        watcher = asyncio.create_task(_cancel_on_disconnect(request, job))
        await _wait_turn(job)
        try:
            job.stage = "listening"
            res = await asyncio.to_thread(_run_recording, path, params, job)
        except asyncio.CancelledError:
            job.cancel.set()  # this handler is going away (shutdown): stop the worker too
            raise
        finally:
            STATE["lock"].release()
    except rp.Cancelled as exc:
        _log(f"recording {rid}: {exc}")
        return _error(STATUS_CANCELLED, "cancelled",
                      f"The recording was stopped ({exc}). The engine is free again.",
                      request_id=rid)
    except rp.RecordingUnavailable as exc:
        # reason is the pipeline's own code (rp.UNAVAILABLE_*); language is null
        # when the cause is not a language (rp.UNAVAILABLE_ALIGNER, TASK-182.09).
        return _error(422, "recording_unavailable", str(exc), reason=exc.code,
                      language=exc.language, request_id=rid)
    except Exception as exc:  # noqa: BLE001 — still the typed shape, never a bare 500
        _log(f"recording {rid}: failed: {exc!r}\n{traceback.format_exc()}")
        return _error(500, "internal_error", f"The recording failed: {exc}",
                      request_id=rid)
    finally:
        if watcher is not None:
            watcher.cancel()
        if STATE["jobs"].get(rid) is job:
            del STATE["jobs"][rid]
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
    return JSONResponse(_recording_json(res, rid))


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
    from .fp16_decode import install as _fp16_decode
    _fp16_decode()  # decoder in fp16, not float32 (TASK-212)
    dt = {"float16": mx.float16, "float32": mx.float32, "bfloat16": mx.bfloat16}.get(
        STATE["dtype"], mx.float16)
    STATE["model"] = STATE["model"] or rp.default_model()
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


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    """A 401 also carries the typed `error` object (DECISIONS §26). The key is
    checked before the form is read, so the mode is not known yet; `detail`
    stays for every client that reads FastAPI's shape today."""
    if exc.status_code == 401:
        return JSONResponse(
            {"detail": exc.detail,
             "error": {"type": "unauthorized", "message": str(exc.detail)}},
            status_code=401, headers=getattr(exc, "headers", None))
    return await http_exception_handler(request, exc)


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
    has_file = upload is not None and hasattr(upload, "read")
    # Recording mode (TASK-182.07). Any other `mode` value falls through to the
    # behavior every client has today: the field is ours, not OpenAI's.
    if str(form.get("mode") or "").strip().lower() == RECORDING_MODE:
        if not has_file:
            return _error(400, "invalid_request", "missing 'file' field: send the "
                          "recording's audio as the multipart field 'file'.",
                          field="file", value=None)
        return await _recording(request, form, upload)
    if not has_file:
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


@app.post("/v1/recordings/{request_id}/cancel")
async def cancel_recording(request_id: str, request: Request):
    """Stop a queued or running recording. Answers at once with 202 and the stage
    it was in; the recording's own request then ends with 499 `cancelled` at the
    next chunk boundary (or pyannote batch), which is when the engine is free.
    Unknown or already finished ids get 404 `not_found` (nothing to stop)."""
    _check_auth(request.headers.get("authorization"))
    job = STATE["jobs"].get(request_id)
    if job is None:
        return _error(404, "not_found",
                      f"no recording with request_id={request_id!r} is queued or running.",
                      request_id=request_id)
    if not job.cancel.is_set():
        _log(f"recording {request_id}: cancel requested ({job.stage})")
    job.request_cancel()
    return JSONResponse({"request_id": request_id, "state": "stopping", "stage": job.stage},
                        status_code=202)


_NO_KEY_ERROR = (
    "refusing to start without an API key ($MYNAH_API_KEY, or the deprecated\n"
    "--api-key).\n"
    "An engine with an empty key set does not mean 'auth disabled' — it rejects\n"
    "EVERY request (401, with or without a key) while still binding\n"
    "its port and answering health checks, so its supervisor sees a 'started'\n"
    "engine that is 100% unusable. That is how the dictation engine stayed\n"
    "broken for 39 hours on 2026-08-18 (it answered 403 to every key); this\n"
    "engine would fail the same way. Fix [server].api_key in ~/.mynah/config.toml\n"
    "(or run `mynah rotate-key`) and restart the service."
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mynah.diarize_serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--api-key", dest="api_key", default="")  # deprecated: $MYNAH_API_KEY (TASK-256)
    p.add_argument("--model", default=None,
                   help="repo to load (default: what the registry's Accurate model serves here)")
    p.add_argument("--dtype", default="float16")
    args = p.parse_args(argv)

    # Same class of defect as _engine_serve, with the failure mode once INVERTED
    # and therefore worse: `_check_auth` used to return early on an empty key
    # set, so a keyless meeting engine served every request to anyone who could
    # reach the port. `_check_auth` now rejects everyone on an empty set (the
    # second lock, TASK-068); this check stays the first one, so a keyless engine
    # dies loudly instead of starting and refusing 100% of its traffic.
    api_key = engine_key.resolve(args.api_key)
    if not api_key:
        raise SystemExit(f"mynah.diarize_serve: {_NO_KEY_ERROR}")

    STATE["model"] = args.model or rp.default_model()
    STATE["dtype"] = args.dtype
    # Stored stripped, because _check_auth strips the token it compares: a key
    # padded with whitespace would otherwise never match, and every request
    # would get 401 while /health stays green (the 08-18 shape again).
    STATE["api_keys"] = {api_key}

    import uvicorn
    threading.Thread(target=_watch_parent, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
