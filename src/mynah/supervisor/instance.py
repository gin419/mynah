"""A single engine instance: one `mlx-qwen3-asr serve` subprocess on one port."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from ..backends import Health, ServeSpec, get_backend
from ..config import Config, InstanceCfg
from ..models import registry
from .. import paths
from .state import InstanceState


def listener_pids(port: int) -> list[int]:
    """Pids currently LISTENING on a local TCP port ([] when unknowable).

    Absolute lsof path: the launchd plist PATH has no /usr/sbin.
    """
    try:
        out = subprocess.run(
            ["/usr/sbin/lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
            capture_output=True, text=True, timeout=5)
    except Exception:  # noqa: BLE001 — identification is best-effort
        return []
    return sorted({int(t) for t in out.stdout.split() if t.isdigit()})


def fire_extra_args(cfg: Config, inst: InstanceCfg) -> tuple[str, ...]:
    """Engine CLI flags derived from config for the FireRed engines (else ())."""
    if not inst.engine.startswith("fireredasr"):
        return ()
    args: list[str] = []
    if not inst.tidy_effective:
        args += ["--tidy", "off"]
    fb = inst.fallback_effective
    args += ["--fallback", fb]
    if fb == "qwen3-asr-1.7b":
        meeting = cfg.instance_by_role("meeting")
        if meeting is not None:
            args += ["--fallback-url", f"http://127.0.0.1:{meeting.port}"]
    return tuple(args)


def engine_model_repo(spec, hf_home: Path) -> tuple[str, bool]:
    """(repo the engine loads, whether it must load it with the hub offline).

    The repo is the model's current weights when they are whole, else legacy
    weights an older Mynah downloaded (TASK-210), so an install keeps serving
    after a backend update until the new download lands; the engine picks the
    new weights up on its next start. A mirror-only repo is loaded offline:
    upstream asks the hub for any repo id first, and only Mynah's mirror holds
    that one."""
    from ..models import serving_repo
    repo = serving_repo(spec, hf_home)
    return repo, bool(spec.mirror_only and repo == spec.hf_repo)


def model_aliases(spec) -> tuple[str, ...]:
    """Every repo id the registry knows for `spec`: its current weights, the
    upstream repo they come from and each earlier build. The Enhance engine
    answers to all of them (TASK-214, see `_llm_serve`): the name a client was
    configured with must keep working whichever build is loaded."""
    names: list[str] = []
    for name in (spec.hf_repo, spec.upstream_repo, *(lg.hf_repo for lg in spec.legacy_repos)):
        if name and name not in names:
            names.append(name)
    return tuple(names)


class ServeInstance:
    def __init__(self, cfg: Config, inst: InstanceCfg):
        self.cfg = cfg
        self.inst = inst
        self.backend = get_backend(inst.engine)
        self.spec_model = registry.get(inst.model)
        self.proc = None
        self._log_fh = None
        self.relay_proc = None
        self._relay_log_fh = None
        self.state = InstanceState(role=inst.role, port=inst.port, model=inst.model)

    # -- properties --
    @property
    def base_url(self) -> str:
        return self.cfg.base_url(self.inst)

    @property
    def log_path(self) -> Path:
        return paths.log_dir() / f"engine-{self.inst.role}.log"

    @property
    def relay_log_path(self) -> Path:
        return paths.log_dir() / f"relay-{self.inst.role}.log"

    # -- lifecycle --
    def start(self) -> None:
        paths.ensure_dirs()
        self._log_fh = self.log_path.open("ab", buffering=0)
        model_repo, offline = engine_model_repo(self.spec_model, self.cfg.hf_home())
        spec = ServeSpec(
            model_repo=model_repo,
            port=self.inst.engine_port,  # internal port when relayed, else public
            api_key=self.cfg.server.api_key,
            role=self.inst.role,
            dtype=self.inst.dtype,
            host="127.0.0.1" if self.inst.relay else self.cfg.server.host,
            diarize=self.inst.diarize,
            extra_args=fire_extra_args(self.cfg, self.inst),
            # Pin the child's HF cache to the config-resolved path: the
            # supervisor's model-presence gate checks cfg.hf_home(), so the
            # engine must resolve the SAME cache no matter how the supervisor
            # was launched (launchd plist, foreground `mynah up`, stale env).
            env={
                "HF_HOME": str(self.cfg.hf_home()),
                # Ownership stamp: which Mynah instance this child belongs to.
                # A machine can run several (a dev checkout, a test run, a
                # second MYNAH_HOME), and their engines are indistinguishable
                # by command line alone — which is how the orphan reaper came
                # to SIGKILL a live instance's engines on 2026-08-20. Stamped
                # explicitly rather than inherited so it is present and
                # RESOLVED no matter how the supervisor was launched (launchd
                # plist, foreground `mynah up`, a shell with no MYNAH_HOME).
                paths.home_env_var(): str(paths.home()),
                **({"HF_HUB_OFFLINE": "1"} if offline else {}),
                **({"MYNAH_LLM_MODEL_ALIASES": ",".join(model_aliases(self.spec_model))}
                   if self.inst.engine == "mlxlm" else {}),
            },
        )
        self.proc = self.backend.serve(spec, stdout=self._log_fh, stderr=self._log_fh)
        self.state.child_pid = self.proc.pid
        self.state.model_repo = model_repo
        self.state.status = "loading"
        self.state.ready = False
        if self.inst.relay:
            self._start_relay()

    def _start_relay(self) -> None:
        self._relay_log_fh = self.relay_log_path.open("ab", buffering=0)
        self.relay_proc = subprocess.Popen(
            [
                sys.executable, "-m", "mynah.relay",
                "--listen-host", self.cfg.server.host,
                "--listen", str(self.inst.port),
                "--upstream-host", "127.0.0.1",
                "--upstream", str(self.inst.engine_port),
            ],
            stdout=self._relay_log_fh, stderr=self._relay_log_fh,
            # Same ownership stamp as the engine child (see start()) — the
            # relay holds the PUBLIC port, so it is the one an orphan sweep
            # most needs to attribute correctly.
            env={**os.environ, paths.home_env_var(): str(paths.home())},
            start_new_session=True,
        )

    def is_alive(self) -> bool:
        engine_ok = self.proc is not None and self.proc.poll() is None
        if not engine_ok:
            return False
        if self.inst.relay:
            return self.relay_proc is not None and self.relay_proc.poll() is None
        return True

    def health(self) -> Health:
        """Probe the engine. Truthy when serving; carries WHY when it is not.

        Returns Health (bool-ish), so `if si.health():` keeps its old meaning
        while callers that must distinguish "no answer" from "answered 403"
        can — the supervisor's restart decision depends on exactly that.
        """
        return self.backend.health(self.base_url, self.cfg.server.api_key, timeout=3.0)

    def _listeners_ours(self) -> bool:
        """True when OUR child is among the pids listening on our port(s).

        A health 200 alone is NOT proof of a successful boot: a stale engine
        from a dead supervisor generation answers on the port while our child
        is still warming — trusting it declared doomed boots "ready", which
        suppressed backoff/breaker accounting (the first-run EADDRINUSE storm).
        The test is "our pid is absent", not "an extra pid is present" — a
        wildcard/IPv6 co-listener on the same port number can't intercept our
        loopback traffic and must not fail a genuinely successful boot.
        Fails open on [] — lsof being unavailable must not fail healthy boots.
        """
        expected = {(self.inst.port,
                     self.relay_proc.pid if self.inst.relay else self.proc.pid)}
        if self.inst.relay:
            expected.add((self.inst.engine_port, self.proc.pid))
        for port, own_pid in expected:
            pids = listener_pids(port)
            if pids and own_pid not in pids:
                return False
        return True

    def wait_until_ready(self, timeout_s: float = 180.0, poll_s: float = 2.0) -> bool:
        """Poll /v1/models until healthy or the process dies / times out."""
        deadline = time.monotonic() + timeout_s
        last = Health(ok=False)
        while time.monotonic() < deadline:
            if not self.is_alive():
                self.state.status = "failed"
                self.state.last_error = f"engine exited (code {self.proc.returncode if self.proc else '?'}) — see {self.log_path.name}"
                return False
            last = self.health()
            if last and self.is_alive() and self._listeners_ours():
                self.state.status = "ready"
                self.state.ready = True
                return True
            time.sleep(poll_s)
        self.state.status = "unhealthy"
        # Say WHY we gave up. A boot that timed out because the engine kept
        # answering 403 is an api_key problem, and "health check timed out"
        # sends whoever reads it hunting for a hang that isn't there.
        # getattr: `health` is a Protocol method — a stub or a third-party
        # backend may still hand back a bare bool, and that must not crash boot.
        self.state.last_error = (
            f"engine rejected our api_key (HTTP {getattr(last, 'status', None)}) "
            f"for the whole {timeout_s:.0f}s boot window — config drift"
            if getattr(last, "auth_failed", False) else "health check timed out"
        )
        return False

    def warmup(self, wav_path: Path) -> None:
        """Send a tiny clip so weights + Metal kernels are hot (kills cold-start lag)."""
        try:
            self.backend.transcribe(
                self.base_url,
                self.cfg.server.api_key,
                str(wav_path),
                response_format="json",
                timeout=120.0,
            )
        except Exception as exc:  # warmup is best-effort
            self.state.last_error = f"warmup skipped: {exc}"

    def stop(self, timeout_s: float = 10.0) -> None:
        for proc in (self.relay_proc, self.proc):
            self._stop_proc(proc, timeout_s)
        self.relay_proc = None
        self.state.status = "stopped"
        self.state.ready = False
        for fh_attr in ("_relay_log_fh", "_log_fh"):
            fh = getattr(self, fh_attr, None)
            if fh:
                try:
                    fh.close()
                except Exception:
                    pass
                setattr(self, fh_attr, None)

    @staticmethod
    def _stop_proc(proc, timeout_s: float) -> None:
        if proc and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=timeout_s)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
