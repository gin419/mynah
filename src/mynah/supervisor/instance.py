"""A single engine instance: one `mlx-qwen3-asr serve` subprocess on one port."""
from __future__ import annotations

import signal
import time
from pathlib import Path

from ..backends import ServeSpec, get_backend
from ..config import Config, InstanceCfg
from ..models import registry
from .. import paths
from .state import InstanceState


class ServeInstance:
    def __init__(self, cfg: Config, inst: InstanceCfg):
        self.cfg = cfg
        self.inst = inst
        self.backend = get_backend(inst.engine)
        self.spec_model = registry.get(inst.model)
        self.proc = None
        self._log_fh = None
        self.state = InstanceState(role=inst.role, port=inst.port, model=inst.model)

    # -- properties --
    @property
    def base_url(self) -> str:
        return self.cfg.base_url(self.inst)

    @property
    def log_path(self) -> Path:
        return paths.log_dir() / f"engine-{self.inst.role}.log"

    # -- lifecycle --
    def start(self) -> None:
        paths.ensure_dirs()
        self._log_fh = self.log_path.open("ab", buffering=0)
        spec = ServeSpec(
            model_repo=self.spec_model.hf_repo,
            port=self.inst.port,
            api_key=self.cfg.server.api_key,
            role=self.inst.role,
            dtype=self.inst.dtype,
            host=self.cfg.server.host,
        )
        self.proc = self.backend.serve(spec, stdout=self._log_fh, stderr=self._log_fh)
        self.state.child_pid = self.proc.pid
        self.state.status = "loading"
        self.state.ready = False

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def health(self) -> bool:
        return self.backend.health(self.base_url, self.cfg.server.api_key, timeout=3.0)

    def wait_until_ready(self, timeout_s: float = 180.0, poll_s: float = 2.0) -> bool:
        """Poll /v1/models until healthy or the process dies / times out."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if not self.is_alive():
                self.state.status = "failed"
                self.state.last_error = f"engine exited (code {self.proc.returncode if self.proc else '?'}) — see {self.log_path.name}"
                return False
            if self.health():
                self.state.status = "ready"
                self.state.ready = True
                return True
            time.sleep(poll_s)
        self.state.status = "unhealthy"
        self.state.last_error = "health check timed out"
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
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=timeout_s)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.state.status = "stopped"
        self.state.ready = False
        if self._log_fh:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
