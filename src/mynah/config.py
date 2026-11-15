"""Configuration: a single TOML file at ~/.mynah/config.toml.

Read with stdlib tomllib (3.11+). Written on `init` from a template with a
freshly minted api key. Parsing is tolerant: missing keys fall back to defaults
so an older/partial config keeps working.

Tolerance has ONE hard limit (learned 2026-08-18): a config that carries no
information at all is a corruption signal, not a request for defaults. An empty
document used to yield `api_key = ""` plus the default instance set, silently —
the supervisor booted engines that rejected 100% of traffic and nothing said
why. `load()` now raises `ConfigError` for an empty document or a missing/blank
`[server].api_key`; everything else stays as forgiving as before.
"""
from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import paths
from .keygen import new_api_key


class ConfigError(Exception):
    """The config file exists but is unusable (empty, truncated, no api key).

    Distinct from FileNotFoundError ("run `mynah init`") and from
    tomllib.TOMLDecodeError ("syntax error"): the file parsed fine, it just
    cannot be used to run a service. Every CLI path catches this and prints a
    plain message — a user with a truncated config must never see a traceback.
    """

# ---- default cleanup prompts -------------------------------------------------

DEFAULT_CLEANUP_PROMPT = (
    "You are a transcript editor. The input is a raw speech-to-text transcript "
    "that may mix Chinese and English. Remove filler words and interjections "
    '(um, uh, "you know", 那个, 就是, and side remarks like "hold on, let me take '
    'this call"), fix obvious typos and mis-recognitions, and add natural '
    "punctuation. Preserve the speaker's original meaning and wording — do NOT "
    "summarize or paraphrase. Keep the transcript's language(s) as-is. Return "
    "only the cleaned transcript text."
)

DEFAULT_SUMMARY_PROMPT = (
    "You are a meeting assistant. The input is a (possibly speaker-labelled) "
    "transcript that may mix Chinese and English. Produce concise minutes: group "
    "by topic/speaker, list decisions and action items. Reply in the transcript's "
    "dominant language. Output only the minutes."
)


# ---- dataclasses -------------------------------------------------------------


@dataclass
class ServerCfg:
    host: str = "127.0.0.1"
    api_key: str = ""


FALLBACK_CHOICES = ("qwen3-asr-0.6b", "qwen3-asr-1.7b", "off")

# The ONNX FireRed build is gone. A config that still names that engine or
# model id is pointed at the default dictation model, not the MLX weights
# (the user may not have them). Other unknown engines are left alone.
_REMOVED_FIRERED_ENGINE = "fireredasr-sherpa"
_REMOVED_FIRERED_MODEL = "fireredasr2-aed"
_REMOVED_FIRERED_FALLBACK_ENGINE = "qwen3-mlx"
_REMOVED_FIRERED_FALLBACK_MODEL = "qwen3-asr-0.6b"

# What config.load() trims off [server].api_key (TASK-192): the whitespace HTTP
# itself treats as padding, and nothing wider.
_ASCII_WS = " \t\r\n"


@dataclass
class InstanceCfg:
    role: str  # "dictation" | "meeting" (free-form; unique per instance)
    engine: str = "qwen3-mlx"
    model: str = "qwen3-asr-0.6b"  # registry id
    port: int = 8765  # the PUBLIC port apps connect to
    dtype: str = "float16"
    warmup: bool = False
    enabled: bool = True
    relay: bool = False  # front the engine with a TCP relay (fixes MacWhisper/CFNetwork)
    diarize: bool = False  # serve the diarizing meeting endpoint (Qwen3-ASR + pyannote)
    # Casing/punctuation tidy of FireRed output. None = default: ON for the
    # FireRed engines, irrelevant (and never applied) for everything else.
    tidy_text: bool | None = None
    # FireRed engines only: who answers when FireRed returns empty / raises.
    # "qwen3-asr-0.6b" (in-process, default) | "qwen3-asr-1.7b" (forwarded to the
    # running meeting instance) | "off".
    fallback: str = "qwen3-asr-0.6b"

    @property
    def fallback_effective(self) -> str:
        return self.fallback if self.fallback in FALLBACK_CHOICES else "qwen3-asr-0.6b"

    @property
    def tidy_effective(self) -> bool:
        if self.tidy_text is not None:
            return bool(self.tidy_text)
        return self.engine.startswith("fireredasr")

    @property
    def engine_port(self) -> int:
        """Port uvicorn actually binds. With a relay, the engine hides on port+10000."""
        return self.port + 10000 if self.relay else self.port


@dataclass
class CleanupCfg:
    backend: str = "lmstudio"  # "lmstudio" | "mlxlm" | "none"
    endpoint: str = "http://127.0.0.1:1234/v1"
    model: str = ""  # e.g. the model id loaded in LM Studio
    timeout_s: int = 120
    system_prompt: str = DEFAULT_CLEANUP_PROMPT
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT


@dataclass
class DiarizationCfg:
    enabled: bool = False
    token: str = ""  # PYANNOTE_AUTH_TOKEN; blank -> fall back to HF login token
    model: str = "pyannote-diarization"


@dataclass
class ModelsCfg:
    # Where `mynah models download` fetches weights from.
    #   "official" -> HuggingFace (default).
    #   "mirror"   -> a self-hosted base URL with manifest.json + per-model
    #                 tarballs (e.g. a Cloudflare R2 bucket) — China-friendly.
    source: str = "official"
    mirror_base_url: str = ""


@dataclass
class PathsCfg:
    hf_home: str = ""  # blank -> paths.default_hf_home()


@dataclass
class Config:
    server: ServerCfg = field(default_factory=ServerCfg)
    instances: list[InstanceCfg] = field(default_factory=list)
    cleanup: CleanupCfg = field(default_factory=CleanupCfg)
    diarization: DiarizationCfg = field(default_factory=DiarizationCfg)
    models: ModelsCfg = field(default_factory=ModelsCfg)
    paths: PathsCfg = field(default_factory=PathsCfg)

    # -- helpers --
    def enabled_instances(self) -> list[InstanceCfg]:
        return [i for i in self.instances if i.enabled]

    def instance_by_role(self, role: str) -> InstanceCfg | None:
        for i in self.instances:
            if i.role == role:
                return i
        return None

    def base_url(self, inst: InstanceCfg) -> str:
        return f"http://{self.server.host}:{inst.port}/v1"

    def hf_home(self) -> Path:
        return Path(self.paths.hf_home).expanduser() if self.paths.hf_home else paths.default_hf_home()


def default_instances() -> list[InstanceCfg]:
    return [
        InstanceCfg(role="dictation", model="qwen3-asr-0.6b", port=8765, warmup=True),
        InstanceCfg(role="meeting", model="qwen3-asr-1.7b", port=8766, warmup=False,
                    relay=True, diarize=True, enabled=False),  # meetings ship in v2
        InstanceCfg(role="enhance", engine="mlxlm", model="qwen3.5-4b", port=8767,
                    warmup=False),
    ]


# ---- load / save -------------------------------------------------------------


def exists() -> bool:
    return paths.config_path().exists()


def load() -> Config:
    """Load config, filling defaults for anything missing.

    Raises FileNotFoundError when the file is absent, tomllib.TOMLDecodeError on
    a syntax error, and ConfigError when the file parses but says nothing usable
    (empty document, or no `[server].api_key`).
    """
    p = paths.config_path()
    if not p.exists():
        raise FileNotFoundError(f"No config at {p}. Run `mynah init` first.")
    with p.open("rb") as fh:
        data = tomllib.load(fh)

    # An empty/truncated document is NOT "a config that happens to want all the
    # defaults" — it is a file that lost its contents. Defaulting it produced the
    # 2026-08-18 outage: `api_key = ""` + the fallback instance set (which has
    # meeting DISABLED), frozen into a supervisor that then 403'd every request
    # and restarted a healthy engine into its own breaker. Fail loudly instead.
    if not data:
        raise ConfigError(
            f"config at {p} is empty or truncated — nothing was read from it. "
            f"Restore a backup, or run `mynah init --force` to recreate it "
            f"(that mints a NEW api key; re-paste it into your apps)."
        )

    server = ServerCfg(**_pick(data.get("server", {}), ServerCfg))
    # No key = an engine that answers 403 to everything while looking "up". The
    # supervisor's own health probe uses this same value, so a blank key also
    # makes the supervisor mistake its healthy engine for a wedged one.
    if not isinstance(server.api_key, str):
        # `api_key = 12345` is an int to tomllib. Coercing it would hand the
        # engines a key the app's config parser can't read (it only takes a
        # quoted string), so say so here instead.
        raise ConfigError(
            f"[server].api_key in {p} must be a quoted string, got "
            f"{type(server.api_key).__name__} — e.g. api_key = \"...\"."
        )
    # ASCII whitespace only: the HTTP side (h11, _engine_serve._trim_bearer, the
    # FireRed/meeting check_auth on a latin-1 header) never strips a full-width
    # or no-break space, and neither does the app. str.strip() would remove one
    # here and make the probe pass while every app request 403s.
    api_key = server.api_key.strip(_ASCII_WS)
    if not api_key:
        raise ConfigError(
            f"[server].api_key is missing or empty in {p} — an engine started "
            f"without a key rejects every request with 403. Set it by hand, or "
            f"run `mynah rotate-key` (config intact) / `mynah init --force`."
        )
    # Trimmed ONCE, here, for every consumer (TASK-192): the supervisor's health
    # probe, the --api-key argv of all three engines, `mynah status`, doctor and
    # the meeting flow all read cfg.server.api_key. A key pasted with a stray
    # space used to reach the dictation engine as-is while the FireRed and
    # meeting engines trimmed it: it worked on two engines and 403'd on the third.
    if not (api_key.isascii() and api_key.isprintable()):
        # A non-ASCII or control character can't travel in an HTTP header the
        # same way from every client (httpx refuses to encode it, the app sends
        # UTF-8, the engines decode latin-1), so no engine could ever match it.
        raise ConfigError(
            f"[server].api_key in {p} contains a non-ASCII or control character "
            f"(a full-width or no-break space pasted from an IME?). Retype it, "
            f"or run `mynah rotate-key`."
        )
    server = replace(server, api_key=api_key)
    cleanup = CleanupCfg(**_pick(data.get("cleanup", {}), CleanupCfg))
    diar = DiarizationCfg(**_pick(data.get("diarization", {}), DiarizationCfg))
    mdl = ModelsCfg(**_pick(data.get("models", {}), ModelsCfg))
    pth = PathsCfg(**_pick(data.get("paths", {}), PathsCfg))

    instances: list[InstanceCfg] = []
    for raw in data.get("instances", []):
        if "role" not in raw:
            continue
        instances.append(InstanceCfg(**_pick(raw, InstanceCfg)))
    if not instances:
        instances = default_instances()
    instances = _retire_removed_firered(instances)

    return Config(server=server, instances=instances, cleanup=cleanup, diarization=diar,
                  models=mdl, paths=pth)


def _is_removed_firered(inst: InstanceCfg) -> bool:
    return inst.engine == _REMOVED_FIRERED_ENGINE or inst.model == _REMOVED_FIRERED_MODEL


def _retire_removed_firered(instances: list[InstanceCfg]) -> list[InstanceCfg]:
    """Rewrite a removed ONNX FireRed selection to Qwen3-ASR 0.6B.

    In memory always, so the supervisor does not look up a deleted engine.
    Persisted with set_instance_fields, which edits the file in place and does
    not call load() (no recursion). One stderr line either way.
    """
    if not any(_is_removed_firered(inst) for inst in instances):
        return instances
    engine, model = _REMOVED_FIRERED_FALLBACK_ENGINE, _REMOVED_FIRERED_FALLBACK_MODEL
    out = [
        replace(inst, engine=engine, model=model) if _is_removed_firered(inst) else inst
        for inst in instances
    ]
    saved = True
    for inst in instances:
        if not _is_removed_firered(inst):
            continue
        try:
            set_instance_fields(inst.role, {"engine": engine, "model": model})
        except (ConfigError, OSError):
            saved = False
    msg = "the ONNX FireRed engine was removed; dictation fell back to Qwen3-ASR 0.6B"
    if not saved:
        msg += " (config file was not updated)"
    print(msg, file=sys.stderr)
    return out


def _pick(raw: dict, cls) -> dict:
    """Keep only keys that are real fields of the dataclass (tolerant parsing)."""
    fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    return {k: v for k, v in raw.items() if k in fields}


def init(force: bool = False) -> Config:
    """Create ~/.mynah, write a default config with a fresh api key. Idempotent."""
    paths.ensure_dirs()
    p = paths.config_path()
    if p.exists() and not force:
        return load()
    api_key = new_api_key()
    # Atomic: a truncate-then-write here is readable as an EMPTY config by any
    # concurrent reader (see paths.atomic_write_text).
    paths.atomic_write_text(p, render_default(api_key), mode=0o600)
    return load()


def render_default(api_key: str) -> str:
    """Render the default config.toml text (prompts inline as multi-line strings)."""
    cu = CleanupCfg()
    # A TOML basic string: a kept key (`mynah config repair`) may carry a quote
    # or backslash that a minted one never does. A no-op for new_api_key().
    api_key = api_key.replace("\\", "\\\\").replace('"', '\\"')
    # Pin the cleanup model to the Enhance instance's HF repo. Leaving it blank
    # makes clients auto-resolve from mlx_lm's /v1/models — but that lists the
    # WHOLE HF cache, so once other (ASR) models are cached the first entry is an
    # ASR model and Enhance silently sends the wrong model → falls back to raw
    # (fillers survive). Pinning avoids that.
    from .models import registry
    try:
        enhance_repo = registry.get("qwen3.5-4b").hf_repo
    except Exception:  # noqa: BLE001
        enhance_repo = ""
    return f'''# Mynah configuration  (chmod 600 — contains your API key)
# Docs: see README.md. Edit and run `mynah restart`.

[server]
host = "127.0.0.1"                 # loopback only; do not expose to the network
api_key = "{api_key}"              # paste THIS into VoiceInk / MacWhisper

# --- ASR engines: one running instance per model, on its own port -------------
# Dictation = fast 0.6B (low latency). Meeting = accurate 1.7B.
[[instances]]
role    = "dictation"
engine  = "qwen3-mlx"
model   = "qwen3-asr-0.6b"         # registry id (see `mynah models list`)
port    = 8765
dtype   = "float16"
warmup  = true                     # send a tiny clip on boot so the 1st word is instant
enabled = true

[[instances]]
role    = "meeting"
engine  = "qwen3-mlx"
model   = "qwen3-asr-1.7b"
port    = 8766
dtype   = "float16"
warmup  = false
enabled = false                    # meetings ship in v2 - set true and download qwen3-asr-1.7b to enable
relay   = true                     # front with a TCP relay; fixes MacWhisper (CFNetwork) timeouts
diarize = true                     # diarizing endpoint: Qwen3-ASR + pyannote, inline 〔发言人N〕 labels

[[instances]]
role    = "enhance"
engine  = "mlxlm"                  # headless mlx_lm.server — Enhance LLM, no LM Studio needed
model   = "qwen3.5-4b"             # registry id; download via `mynah models download qwen3.5-4b`
port    = 8767
warmup  = false
enabled = true

# --- Cleanup / Enhance LLM ----------------------------------------------------
# backend: "mlxlm" (supervised, default) | "lmstudio" | "none"
[cleanup]
backend   = "mlxlm"
endpoint  = "http://127.0.0.1:8767/v1"   # the supervised enhance instance above
model     = "{enhance_repo}"       # pin the Enhance model (blank auto-resolve mis-picks an ASR model)
timeout_s = 120
system_prompt = """{cu.system_prompt}"""
summary_prompt = """{cu.summary_prompt}"""

# --- Speaker diarization (meeting CLI only; needs gated pyannote model) --------
[diarization]
enabled = false
token   = ""                       # PYANNOTE_AUTH_TOKEN; blank -> use your HF login token
model   = "pyannote-diarization"

# --- Model download source ----------------------------------------------------
# Fresh configs default to the self-hosted mirror so terminal-driven downloads
# work on China networks too (the CLI auto-falls back to HuggingFace on any
# mirror error). Deliberately NOT migrated into existing configs — a user who
# edited [models] keeps their choice; re-render with `mynah init --force`.
[models]
source          = "mirror"         # "official" (HuggingFace) | "mirror"
mirror_base_url = "https://dl.mynah.ginslife.uk"  # dir with manifest.json + tarballs

[paths]
hf_home = ""                       # blank -> reuse ~/.cache/huggingface
'''


# ---- targeted, atomic instance edit -------------------------------------------


def set_instance_fields(role: str, fields: "dict[str, str | bool]") -> None:
    """Set string keys (e.g. engine, model) inside ONE `[[instances]]` block.

    Same discipline as `mynah instance enable|disable`: the file carries
    comments, the api key and multi-line prompts, so it is edited line by line
    (touching only the named keys in the matching block), validated with
    tomllib BEFORE anything is written, then replaced atomically
    (`paths.atomic_write_text`). A failed edit leaves the file untouched.

    Raises ConfigError when the role is absent or the edit would not parse.
    """
    import re

    p = paths.config_path()
    original = p.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(original)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"config does not parse: {exc}") from exc
    roles = [raw.get("role", "?") for raw in data.get("instances", [])]
    if role not in roles:
        raise ConfigError(f"no instance with role '{role}' (available: {', '.join(roles) or 'none'})")
    idx = roles.index(role)

    lines = original.splitlines(keepends=True)
    header_re = re.compile(r"^\s*\[\[instances\]\]\s*(#.*)?$")
    starts = [i for i, ln in enumerate(lines) if header_re.match(ln)]
    if idx >= len(starts):
        raise ConfigError("could not locate the [[instances]] block — edit config.toml manually")
    start = starts[idx]
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if re.match(r"^\s*\[", lines[i]):
            end = i
            break

    for key, value in fields.items():
        is_bool = isinstance(value, bool)
        if not re.fullmatch(r"[a-z_]+", key) or (not is_bool and (
                '"' in value or "\\" in value or "\n" in value)):
            raise ConfigError(f"refusing to write unsafe config field {key!r}")
        literal = ("true" if value else "false") if is_bool else f'"{value}"'
        key_re = re.compile(rf"^(\s*{key}\s*=\s*)(?:\"[^\"]*\"|true|false)")
        for i in range(start + 1, end):
            if key_re.match(lines[i]):
                # Keep any trailing inline comment on the line.
                tail = lines[i][key_re.match(lines[i]).end():]
                lead = key_re.match(lines[i]).group(1)
                lines[i] = f'{lead}{literal}{tail}'
                break
        else:
            j = end
            while j > start + 1 and lines[j - 1].strip() == "":
                j -= 1
            lines.insert(j, f'{key} = {literal}\n')
            end += 1
    new_text = "".join(lines)
    try:
        check = tomllib.loads(new_text)
        got = check["instances"][idx]
        ok = (all(got.get(k) == v for k, v in fields.items())
              and [r.get("role", "?") for r in check["instances"]] == roles)
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        raise ConfigError("edit produced an invalid config; nothing was written")
    paths.atomic_write_text(p, new_text, mode=0o600)
