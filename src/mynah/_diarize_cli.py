"""``python -m mynah._diarize_cli <args>`` — upstream ``mlx_qwen3_asr`` CLI with Mynah's patches.

``mynah transcribe --diarize`` shells out to the offline CLI in a separate
process, so a patch applied in the parent never reaches it. This entry point
applies ``diarize_device.install()`` (pyannote on MPS) and
``silence_guard.install()`` (TASK-177) in the child, then hands off to the upstream
CLI ``main`` unchanged (same argv, flags, outputs and exit codes).
"""
from __future__ import annotations


def main():
    from mynah.diarize_device import install
    from mynah.silence_guard import install as silence_guard

    install()
    silence_guard()  # no context-hint text out of silent chunks (TASK-177)
    from mlx_qwen3_asr.cli import main as upstream_main

    return upstream_main()


if __name__ == "__main__":
    raise SystemExit(main())
