---
id: TASK-9
title: 会议引擎 on-demand / idle-unload 模式
status: To Do
assignee: []
created_date: '2026-11-30T01:56:25Z'
labels:
  - roadmap
  - performance
dependencies: []
references:
  - README.md
  - src/mynah/supervisor
priority: low
type: feature
ordinal: 9000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
README.md Roadmap：为重型会议引擎增加按需加载 / 空闲卸载模式，降低常驻内存占用。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 会议引擎可配置为不常驻，首次请求时加载
- [ ] #2 空闲超时后自动卸载模型，释放内存
- [ ] #3 supervisor 健康检查与自动重启兼容该模式
<!-- AC:END -->
