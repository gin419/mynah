"""Mynah — local, privacy-first voice backend for Apple Silicon.

Mynah supervises two Qwen3-ASR (MLX) engines — a snappy 0.6B for dictation and
an accurate 1.7B for meetings — behind OpenAI-compatible HTTP endpoints that
VoiceInk and MacWhisper point at, plus a swappable cleanup LLM and a diarized
meeting-transcription pipeline. Everything runs on-device.

The project name is intentionally a single constant so it is trivial to rename.
"""

# --- the rename constant: change this (+ the package dir + pyproject name) to rename ---
PROJECT = "mynah"
DISPLAY_NAME = "Mynah"
__version__ = "0.1.1"
