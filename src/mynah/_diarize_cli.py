"""``python -m mynah._diarize_cli <args>`` — upstream ``mlx_qwen3_asr`` CLI, pyannote on MPS.

``mynah transcribe --diarize`` shells out to the offline CLI in a separate
process, so a patch applied in the parent never reaches it. This entry point
applies ``diarize_device.install()`` in the child, then hands off to the upstream
CLI ``main`` unchanged (same argv, flags, outputs and exit codes).
"""
from __future__ import annotations


def main():
    from mynah.diarize_device import install

    install()
    from mlx_qwen3_asr.cli import main as upstream_main

    return upstream_main()


if __name__ == "__main__":
    raise SystemExit(main())
