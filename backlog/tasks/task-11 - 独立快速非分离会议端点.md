---
id: TASK-11
title: 独立快速非分离会议端点
status: To Do
assignee: []
created_date: '2026-11-30T01:56:28Z'
labels:
  - roadmap
  - api
dependencies: []
references:
  - README.md
  - src/mynah/config.py
priority: low
type: feature
ordinal: 11000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
README.md Roadmap：可选的独立快速（非 diarizing）会议端点，与现有 :8766 分离端点并存，满足只要速度不要说话人的场景。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 新增独立实例配置，支持非分离快速会议转录
- [ ] #2 与现有 :8766 diarize 端点不冲突
- [ ] #3 文档说明何时选择哪个端点
<!-- AC:END -->
