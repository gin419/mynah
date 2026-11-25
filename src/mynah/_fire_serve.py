"""FireRedASR2-AED engine server (two runtimes: sherpa-onnx ONNX, or MLX).

`--runtime sherpa` (default) loads the k2-fsa int8 ONNX conversion;
`--runtime mlx` loads `mlx-community/FireRedASR2-AED-mlx` through mlx-audio.
Everything else (normalisation, empty -> Qwen fallback, HTTP surface) is shared.

Serves the same OpenAI-compatible surface as the Qwen engine —
`POST /v1/audio/transcriptions`, `GET /v1/models` (the supervisor's health
probe), `GET /health`, `GET /mynah/env` — so VoiceInk / Mynah.app need no change
to talk to it.

Three guarantees that the raw engine does NOT give (task-160 / task-162):

1. LEVEL NORMALISATION. FireRedASR2-AED can return "" with no error on a quiet
   clip. Input is peak-normalised first (see `audio_norm.normalise_level`).
2. EMPTY -> FALLBACK. If FireRed still yields nothing (or raises), the clip is
   re-run through the default Qwen3-ASR-0.6B, loaded lazily IN THIS PROCESS the
   first time it is needed (never at boot — most users never hit it). The
   fallback is logged, and the response is still a normal, valid one.
3. NEVER CRASH ON ODD INPUT. Undecodable / empty / absurd audio gets a clean
   4xx; an engine exception becomes the fallback path; nothing here takes the
   process down.

The decision logic lives in `FireService`, which takes engines as plain
callables, so it is unit-tested with fakes and no model weights.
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
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from . import audio_norm, engine_key

FALLBACK_HF_REPO = "Qwen/Qwen3-ASR-0.6B"
PRIMARY_NAME = "fireredasr2-aed"
PRIMARY_NAME_MLX = "fireredasr2-aed-mlx"
FALLBACK_NAME = "qwen3-asr-0.6b"
FALLBACK_NAME_17B = "qwen3-asr-1.7b"
FALLBACK_TARGETS = (FALLBACK_NAME, FALLBACK_NAME_17B, "off")


class FireEngineError(RuntimeError):
    """The primary engine raised and no fallback produced an answer."""

# Anything longer than this is refused rather than chunked for minutes on a
# dictation endpoint (a runaway upload must not pin the engine thread).
MAX_AUDIO_SECONDS = 30 * 60

Engine = Callable[[np.ndarray], str]

# sherpa-onnx emits tag tokens such as "<sil>" for silence; they are not text.
_SPECIAL = re.compile(r"<[A-Za-z_|]{1,16}>")


def _log(msg: str) -> None:
    print(f"[mynah.fire] {msg}", flush=True)


# --------------------------------------------------------------------- service
class FireService:
    """Normalise -> primary -> (empty|error ? lazy fallback). No I/O, no HTTP."""

    def __init__(self, primary: Engine, fallback_factory: Callable[[], Engine] | None,
                 *, log: Callable[[str], None] = _log, primary_name: str = PRIMARY_NAME,
                 tidy: Callable[[str], str] | None = None,
                 fallback: str = FALLBACK_NAME,
                 forward: Callable[[np.ndarray], str] | None = None):
        if fallback not in FALLBACK_TARGETS:
            raise ValueError(f"unknown fallback {fallback!r}")
        self.fallback = fallback
        self._forward = forward  # 1.7B: ask the already-running meeting instance
        self.primary_name = primary_name
        self._tidy = tidy  # applied to FireRed's own output only; the Qwen fallback is untouched
        self._primary = primary
        self._fallback_factory = fallback_factory
        self._fallback: Engine | None = None
        self._fallback_failed = False
        self._log = log
        self.fallback_count = 0

    @property
    def fallback_loaded(self) -> bool:
        return self._fallback is not None

    def _run_primary(self, samples: np.ndarray) -> str:
        parts = []
        for piece in audio_norm.split_for_engine(samples):
            parts.append((self._primary(piece) or "").strip())
        return audio_norm.join_texts(parts)

    def _get_fallback(self) -> Engine | None:
        if self._fallback is not None:
            return self._fallback
        if self._fallback_factory is None or self._fallback_failed:
            return None
        try:
            self._log(f"loading fallback engine {FALLBACK_NAME} (first use)")
            self._fallback = self._fallback_factory()
        except Exception as exc:  # noqa: BLE001 — a missing fallback must not crash the request
            self._fallback_failed = True
            self._log(f"fallback engine unavailable: {type(exc).__name__}: {exc}")
            return None
        return self._fallback

    def _apply_tidy(self, text: str) -> str:
        if self._tidy is None:
            return text
        try:
            return self._tidy(text) or text
        except Exception as exc:  # noqa: BLE001 — tidy must never lose a transcript
            self._log(f"tidy failed ({type(exc).__name__}); returning raw text")
            return text

    def transcribe(self, samples: np.ndarray) -> tuple[str, str]:
        """Return (text, engine_used). Never raises on engine trouble."""
        if samples is None or samples.size == 0:
            return "", self.primary_name
        x, gain = audio_norm.normalise_level(samples)
        text = ""
        reason = "empty result"
        try:
            text = self._run_primary(x)
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"
            self._log(f"primary engine error: {reason}")
        if text.strip():
            return self._apply_tidy(text.strip()), self.primary_name

        # Pure silence is an honest empty answer: don't spend a model load on it.
        if audio_norm.peak_of(samples) <= audio_norm.SILENCE_PEAK:
            return "", self.primary_name

        if self.fallback == "off":
            if reason != "empty result":
                raise FireEngineError(reason)
            return "", self.primary_name  # honest (possibly empty) result

        if self.fallback == FALLBACK_NAME_17B:
            return self._fallback_17b(x, samples, gain, reason)

        fb = self._get_fallback()
        if fb is None:
            return "", self.primary_name
        self.fallback_count += 1
        self._log(f"FALLBACK to {FALLBACK_NAME} (in-process): {self.primary_name} gave {reason} "
                  f"(peak={audio_norm.peak_of(samples):.4f}, gain={gain:.1f}x, "
                  f"fallbacks so far={self.fallback_count})")
        try:
            return (fb(x) or "").strip(), FALLBACK_NAME
        except Exception as exc:  # noqa: BLE001
            self._log(f"fallback engine error: {type(exc).__name__}: {exc}")
            return "", FALLBACK_NAME

    def _fallback_17b(self, x, samples, gain, reason) -> tuple[str, str]:
        """Forward to the meeting instance's 1.7B; never loads a second copy."""
        self.fallback_count += 1
        self._log(f"FALLBACK to {FALLBACK_NAME_17B} (meeting instance): {self.primary_name} gave "
                  f"{reason} (peak={audio_norm.peak_of(samples):.4f}, gain={gain:.1f}x, "
                  f"fallbacks so far={self.fallback_count})")
        try:
            if self._forward is None:
                raise RuntimeError("no meeting instance configured")
            return (self._forward(x) or "").strip(), FALLBACK_NAME_17B
        except Exception as exc:  # noqa: BLE001 — forward failure falls through
            self._log(f"fallback forward failed: {type(exc).__name__}: {exc}")
            if reason != "empty result":
                raise FireEngineError(reason) from exc
            return "", self.primary_name


# ---------------------------------------------------------------- real engines
def find_model_dir(model_repo: str) -> Path:
    """Resolve the cached snapshot dir for `model_repo` (offline; HF_HOME pinned
    by the supervisor)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model_repo, local_files_only=True))


def build_sherpa_engine(model_dir: Path, num_threads: int = 4) -> Engine:
    import sherpa_onnx

    enc = model_dir / "encoder.int8.onnx"
    dec = model_dir / "decoder.int8.onnx"
    tok = model_dir / "tokens.txt"
    for f in (enc, dec, tok):
        if not f.exists():
            raise FileNotFoundError(f"FireRed model file missing: {f.name} (in {model_dir})")
    rec = sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
        encoder=str(enc), decoder=str(dec), tokens=str(tok),
        num_threads=num_threads, decoding_method="greedy_search")

    def run(samples: np.ndarray) -> str:
        s = rec.create_stream()
        s.accept_waveform(audio_norm.SAMPLE_RATE, samples.astype(np.float32))
        rec.decode_stream(s)
        return _SPECIAL.sub("", s.result.text or "").strip()

    return run


def build_mlx_engine(model_dir: Path, dtype: str = "float16", beam_size: int = 3) -> Engine:
    """FireRedASR2-AED through mlx-audio (MIT) from the MLX weights directory.

    The published weights are float32 (4.57 GB); `dtype="float16"` halves the
    resident size. The model must be built AND run on the same thread (MLX binds
    GPU streams per thread) — `create_app` runs the whole factory on the worker.
    """
    import mlx.core as mx
    from mlx.utils import tree_map
    from mlx_audio.stt.utils import load_model

    for name in ("model.safetensors", "config.json", "dict.txt", "cmvn.json"):
        if not (model_dir / name).exists():
            raise FileNotFoundError(f"FireRed MLX file missing: {name} (in {model_dir})")
    model = load_model(str(model_dir))
    if dtype in ("float16", "bfloat16"):
        target = getattr(mx, dtype)
        model.update(tree_map(
            lambda p: p.astype(target) if isinstance(p, mx.array) and p.dtype == mx.float32 else p,
            model.parameters()))
        mx.eval(model.parameters())

    def run(samples: np.ndarray) -> str:
        out = model.generate(mx.array(samples.astype(np.float32)), beam_size=beam_size)
        return _SPECIAL.sub("", getattr(out, "text", "") or "").strip()

    run(np.full(16000, 1e-3, np.float32))  # compile / warm on this thread
    return run


_DIARIZE_LABEL = re.compile(r"〔[^〕]{0,24}〕\s*")


def build_meeting_forward(base_url: str, api_key: str, *, timeout: float = 60.0) -> Engine:
    """POST the audio (16 kHz mono wav) to the running meeting instance.

    The meeting instance serves diarized text; the `〔发言人N〕` labels are
    stripped so a dictation answer is plain text.
    """
    import io
    import wave

    import httpx

    url = base_url.rstrip("/") + "/v1/audio/transcriptions"

    def run(samples: np.ndarray) -> str:
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(audio_norm.SAMPLE_RATE)
            w.writeframes(pcm.tobytes())
        r = httpx.post(url, headers={"Authorization": f"Bearer {api_key}"},
                       files={"file": ("fallback.wav", buf.getvalue(), "audio/wav")},
                       data={"response_format": "json"}, timeout=timeout)
        r.raise_for_status()
        return _DIARIZE_LABEL.sub("", str(r.json().get("text", ""))).strip()

    return run


def build_qwen_fallback() -> Engine:
    """Qwen3-ASR-0.6B in-process. Loaded from the local cache only: the serving
    process never downloads (same rule as every other engine)."""
    import mlx.core as mx
    from mlx_qwen3_asr.session import Session

    from huggingface_hub import snapshot_download

    from .fp16_decode import install as fp16_decode
    # FireRed runs as its own process, so the patch the other engines install
    # never reaches this fallback; it has to be installed here too.
    fp16_decode()  # decoder in fp16, not float32 (TASK-212)
    snapshot_download(FALLBACK_HF_REPO, local_files_only=True)  # raises if not cached
    session = Session(FALLBACK_HF_REPO, dtype=mx.float16)

    def run(samples: np.ndarray) -> str:
        res = session.transcribe(samples.astype(np.float32))
        return getattr(res, "text", "") or ""

    return run


def load_samples(path: str) -> np.ndarray:
    """Decode any audio file to 16 kHz mono float32 (ffmpeg for non-wav)."""
    try:
        from mlx_qwen3_asr.audio import load_audio_np
    except ImportError:
        import wave
        with wave.open(path, "rb") as w:
            if w.getsampwidth() != 2 or w.getframerate() != audio_norm.SAMPLE_RATE:
                raise ValueError("unsupported wav (need 16 kHz 16-bit without mlx_qwen3_asr)")
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if w.getnchannels() > 1:
                raw = raw.reshape(-1, w.getnchannels()).mean(axis=1)
            return (raw.astype(np.float32) / 32768.0)
    return load_audio_np(path)


# ------------------------------------------------------------------------- app
STATE: dict = {"api_keys": set(), "model": "", "service": None, "ready": False}


def _watch_parent() -> None:
    while True:
        time.sleep(3)
        if os.getppid() == 1:
            os._exit(0)


def create_app(service_factory: Callable[[], FireService], *, api_keys: set[str],
               model_name: str = PRIMARY_NAME,
               loader: Callable[[str], np.ndarray] = load_samples):

    from ._engine_serve import _add_env_route

    holder: dict = {"service": None}
    # ONE worker thread runs every transcription: ONNX does not care, but MLX
    # binds GPU streams per thread, so the lazily loaded Qwen fallback must load
    # AND run on the same thread for its whole life.
    primary_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fire")

    @asynccontextmanager
    async def lifespan(app_):
        _log(f"loading {model_name} ...")
        # Build on the SAME worker thread that will run inference (MLX streams).
        holder["service"] = await asyncio.get_running_loop().run_in_executor(
            primary_pool, service_factory)
        holder["lock"] = asyncio.Lock()
        _log("engine ready")
        yield

    app = FastAPI(title="mynah-fire", lifespan=lifespan)
    _add_env_route(app)

    def check_auth(authorization: str | None) -> None:
        """Every route but /health and /mynah/env needs a key from `api_keys`.

        An empty key set is a closed door: it rejects every request, the same as
        the ASR and meeting engines (TASK-189, after TASK-068). It used to read
        as "auth disabled", so a FireRed engine that ever ran without a key would
        have served anyone who reached the port. main() refuses to start keyless;
        this is the second lock, for any path that builds the app without going
        through main(). A blank token never matches, even if a blank key ever got
        into the set.
        """
        tok = (authorization or "").removeprefix("Bearer ").strip()
        if not api_keys or not tok or tok not in api_keys:
            raise HTTPException(status_code=401, detail="invalid api key")

    @app.get("/health")
    async def health():
        return {"status": "ok", "ready": holder["service"] is not None}

    @app.get("/v1/models")
    async def models(request: Request):
        check_auth(request.headers.get("authorization"))
        return {"object": "list",
                "data": [{"id": model_name, "object": "model", "owned_by": "mynah"}]}

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        check_auth(request.headers.get("authorization"))
        service: FireService = holder["service"]
        try:
            form = await request.form()
        except Exception:  # noqa: BLE001 — malformed multipart
            raise HTTPException(status_code=400, detail="could not parse form body")
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="missing 'file' field")
        fmt = str(form.get("response_format") or "json").strip().lower()
        data = await upload.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty audio file")
        suffix = Path(getattr(upload, "filename", None) or "audio").suffix or ".wav"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            tmp.write(data)
            tmp.close()
            try:
                samples = await asyncio.to_thread(loader, tmp.name)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400,
                                    detail=f"could not decode audio: {type(exc).__name__}")
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
        if samples.size == 0:
            raise HTTPException(status_code=400, detail="audio contains no samples")
        if samples.size > MAX_AUDIO_SECONDS * audio_norm.SAMPLE_RATE:
            raise HTTPException(status_code=413, detail="audio too long")

        async with holder["lock"]:
            try:
                text, used = await asyncio.get_running_loop().run_in_executor(
                    primary_pool, service.transcribe, samples)
            except FireEngineError as exc:
                raise HTTPException(status_code=502, detail=f"engine error: {exc}")
        if fmt == "text":
            return PlainTextResponse(text)
        return JSONResponse({"text": text, "engine": used})

    return app


_NO_KEY_ERROR = (
    "refusing to start without an API key ($MYNAH_API_KEY, or the deprecated "
    "--api-key; an empty key set rejects every "
    "request while /health stays green; see mynah._engine_serve). Fix [server].api_key in "
    "~/.mynah/config.toml (or run `mynah rotate-key`) and restart."
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mynah._fire_serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--api-key", dest="api_key", default="")  # deprecated: $MYNAH_API_KEY (TASK-256)
    p.add_argument("--runtime", choices=("sherpa", "mlx"), default="sherpa")
    p.add_argument("--model", default="")
    p.add_argument("--dtype", default="float16")  # mlx runtime only; sherpa ignores it
    p.add_argument("--tidy", choices=("on", "off"), default="on")  # casing + punctuation
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fallback", choices=FALLBACK_TARGETS, default=FALLBACK_NAME)
    p.add_argument("--fallback-url", default="")  # meeting instance, for qwen3-asr-1.7b
    args = p.parse_args(argv)
    # The first lock: a keyless FireRed engine dies loudly instead of starting
    # and refusing 100% of its traffic (check_auth is the second lock, TASK-189).
    # Stored stripped, because check_auth strips the token it compares: a key
    # padded with whitespace would otherwise never match, and every request
    # would get 401 while /health stays green (the 08-18 shape again).
    api_key = engine_key.resolve(args.api_key)
    if not api_key:
        raise SystemExit(f"mynah._fire_serve: {_NO_KEY_ERROR}")

    runtime = args.runtime
    name = PRIMARY_NAME_MLX if runtime == "mlx" else PRIMARY_NAME
    repo = args.model or ("mlx-community/FireRedASR2-AED-mlx" if runtime == "mlx" else
                          "csukuangfj2/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26")

    def factory() -> FireService:
        if runtime == "mlx":
            engine = build_mlx_engine(find_model_dir(repo), args.dtype)
        else:
            engine = build_sherpa_engine(find_model_dir(repo), args.threads)
        tidy_fn = None
        if args.tidy == "on":
            from . import tidy as tidy_mod
            terms = tidy_mod.load_terms()
            tidy_fn = lambda t: tidy_mod.tidy(t, terms)  # noqa: E731
        fwd = None
        if args.fallback == FALLBACK_NAME_17B and args.fallback_url:
            fwd = build_meeting_forward(args.fallback_url, api_key)
        return FireService(engine, build_qwen_fallback, primary_name=name, tidy=tidy_fn,
                           fallback=args.fallback, forward=fwd)

    import uvicorn
    threading.Thread(target=_watch_parent, daemon=True).start()
    app = create_app(factory, api_keys={api_key}, model_name=name)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
