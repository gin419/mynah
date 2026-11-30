---
id: TASK-6
title: FireRed task-160 空输出问题复测
status: To Do
assignee: []
created_date: '2026-11-30T01:55:57Z'
labels:
  - firered
  - bug
dependencies: []
references:
  - src/mynah/_fire_serve.py
  - DECISIONS.md
priority: low
type: bug
ordinal: 6000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
DECISIONS.md §21 明确「未做」：FireRed task-160 空输出 44 s 原始 wav 未复测（无该文件）。

需要获取该原始音频文件，验证音量归一化与空结果回落是否已解决问题。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 获取 task-160 的 44 s 原始 wav 文件
- [ ] #2 在 FireRed ONNX 引擎上复现并验证归一化后输出正常
- [ ] #3 在 FireRed MLX 引擎上复现并验证归一化后输出正常
<!-- AC:END -->
