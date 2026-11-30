---
id: TASK-8
title: Cross-platform 支持（Windows / Intel Mac）
status: To Do
assignee: []
created_date: '2026-11-30T01:56:24Z'
labels:
  - roadmap
  - cross-platform
dependencies: []
references:
  - README.md
priority: low
type: feature
ordinal: 8000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
README.md Roadmap：通过可插拔非 MLX 后端（whisper.cpp / ONNX / CUDA）支持 Windows 与 Intel Mac。

MLX 仅支持 Apple Silicon，需先做技术难度评估。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 完成非 MLX 后端技术选型与难度评估
- [ ] #2 定义可插拔后端接口，保持现有 OpenAI 兼容 API 不变
- [ ] #3 至少在 Windows 或 Intel Mac 之一上跑通基础转录
<!-- AC:END -->
