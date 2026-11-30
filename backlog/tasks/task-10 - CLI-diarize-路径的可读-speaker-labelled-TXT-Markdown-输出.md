---
id: TASK-10
title: CLI diarize 路径的可读 speaker-labelled TXT/Markdown 输出
status: To Do
assignee: []
created_date: '2026-11-30T01:56:27Z'
labels:
  - roadmap
  - cli
  - diarization
dependencies: []
references:
  - README.md
  - src/mynah/meetings/flow.py
priority: low
type: feature
ordinal: 10000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
README.md Roadmap：mynah transcribe --diarize 目前输出 SRT/JSON，需增加适合阅读的带说话人标签的 TXT/Markdown 格式。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 mynah transcribe --diarize -f txt 输出带说话人标签的纯文本
- [ ] #2 mynah transcribe --diarize -f md 输出带说话人标签的 Markdown
- [ ] #3 输出保留时间戳（可选）与说话人分段
<!-- AC:END -->
