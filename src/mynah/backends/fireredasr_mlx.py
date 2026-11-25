"""FireRedASR2-AED backend — MLX runtime (mlx-audio), served by `mynah._fire_serve`.

Same server, same HTTP surface, same guarantees as the sherpa-onnx build; only
`--runtime mlx` differs. OPTIONAL and ADVANCED (see models.registry `advanced`).
"""
from __future__ import annotations

import os
import subprocess
import sys

from .. import engine_key
from .base import ServeSpec
from .fireredasr_sherpa import ENGINE_MODULE, FireRedSherpaBackend


class FireRedMlxBackend(FireRedSherpaBackend):
    id = "fireredasr-mlx"

    def serve(self, spec: ServeSpec, *, stdout, stderr) -> subprocess.Popen:
        cmd = [
            sys.executable, "-m", ENGINE_MODULE,
            "--runtime", "mlx",
            "--host", spec.host,
            "--port", str(spec.port),
            "--model", spec.model_repo,
            "--dtype", spec.dtype,
            *spec.extra_args,
        ]
        # The key goes in the environment, never argv (TASK-256).
        env = engine_key.child_env({**os.environ, "HF_HUB_OFFLINE": "1", **spec.env},
                                   spec.api_key)
        return subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env,
                                start_new_session=True)
