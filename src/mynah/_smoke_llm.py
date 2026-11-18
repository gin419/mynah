"""Child process of models/smoke.py: load an Enhance (mlx-lm) build the way the
engine does and have it write one short answer (TASK-214).

Run by `mynah models download` right after a Mynah-built Enhance model arrives,
with HF_HOME pointing at the cache it landed in and HF_HUB_OFFLINE=1. The model
is asked to repeat one fixed sentence, decoded greedily with thinking off (the
template setting every Enhance request uses). Prints one line
`MYNAH_SMOKE_RESULT {"text": ...}` and exits 0, or prints
`MYNAH_SMOKE_RESULT {"error": ...}` and exits 1. Anything worse (a crash in MLX,
a hang) is the parent's to notice.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

SYSTEM = "Repeat the user's sentence exactly. Output only that sentence."
MAX_TOKENS = 48


def _emit(payload: dict) -> None:
    from mynah.models.smoke import RESULT_PREFIX

    print(RESULT_PREFIX + json.dumps(payload, ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mynah._smoke_llm")
    p.add_argument("--model", required=True)
    p.add_argument("--sentence", required=True)
    args = p.parse_args(argv)
    t0 = time.monotonic()
    try:
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = load(args.model)
        loaded = time.monotonic() - t0
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": args.sentence}],
            add_generation_prompt=True, enable_thinking=False)
        text = generate(model, tokenizer, prompt, max_tokens=MAX_TOKENS,
                        sampler=make_sampler(0.0), verbose=False)
        if not isinstance(text, str):
            raise TypeError(f"generate returned {type(text).__name__}, not text")
    except Exception as exc:  # noqa: BLE001 - the parent wants every failure as data
        _emit({"error": f"{type(exc).__name__}: {exc}"[:500]})
        return 1
    _emit({"text": text, "load_s": round(loaded, 2), "total_s": round(time.monotonic() - t0, 2)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
