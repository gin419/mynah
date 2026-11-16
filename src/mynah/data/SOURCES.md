# Bundled audio

- `warmup_1s.wav`: one second without speech, the engines' main-thread warmup.
- `smoke_test_en_5s.wav`: the smoke test a Mynah-built model must pass on the
  user's Mac before it replaces earlier weights (TASK-210, `models/smoke.py`).
  The first 5.0 s of LibriVox's recording of *The Gettysburg Address*, read by
  John Greenman (archive.org item `gettysburg_johng_librivox`, file
  `gettysburg_address_64kb.mp3`, sha256 `195ca28f…cb82`), which says "This is a
  LibriVox recording. All LibriVox recordings are in the public domain."
  Public domain (LibriVox; archive.org licence
  `http://creativecommons.org/licenses/publicdomain/`). Converted with
  `ffmpeg -t 5.0 -af afade=t=out:st=4.8:d=0.2 -ac 1 -ar 16000 -sample_fmt s16`.
