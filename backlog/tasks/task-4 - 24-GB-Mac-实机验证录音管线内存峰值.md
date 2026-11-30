---
id: TASK-4
title: 24 GB Mac 实机验证录音管线内存峰值
status: To Do
assignee: []
created_date: '2026-11-30T01:55:54Z'
labels:
  - recording
  - performance
  - hardware
dependencies: []
references:
  - DECISIONS.md
  - src/mynah/recording_pipeline.py
priority: medium
type: task
ordinal: 4000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
DECISIONS.md §26 提到：两小时录音峰值 footprint 约 17 GB，需要实机确认 24 GB Mac 能否稳定运行 TASK-182.09 / 182.23 场景。

当前机器为 M4 Max 128 GB，无法直接验证 24 GB 限制下的行为。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 在 24 GB Apple Silicon Mac 上跑完 01.m4a 全长录音
- [ ] #2 在 24 GB Apple Silicon Mac 上跑完两小时录音，无 OOM/崩溃
- [ ] #3 记录墙钟、最大 RSS、峰值 footprint 并与 128 GB 结果对比
<!-- AC:END -->
