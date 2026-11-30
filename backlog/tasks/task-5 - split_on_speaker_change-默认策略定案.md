---
id: TASK-5
title: split_on_speaker_change 默认策略定案
status: To Do
assignee: []
created_date: '2026-11-30T01:55:56Z'
labels:
  - recording
  - diarization
  - product
dependencies: []
references:
  - src/mynah/recording_pipeline.py
  - DECISIONS.md
priority: low
type: spike
ordinal: 5000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
DECISIONS.md §24：录音管线的 split_on_speaker_change 已实现但默认关闭。需要拿修正稿核实剩余 13 处切点是否正确，再决定是否默认开启。

已验证：01.m4a 上 22 处切点中，6 处真两人连说全部命中，但至少 3 处为 pyannote 把同一人拆开导致的错切。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 用修正稿逐条核实 22 处切点（或抽样核实剩余 13 处）
- [ ] #2 给出默认开/关的明确结论与理由
- [ ] #3 若默认开启，更新 recording_pipeline.py 默认值与相关文档
<!-- AC:END -->
