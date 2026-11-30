---
id: TASK-7
title: Standalone dictation app
status: To Do
assignee: []
created_date: '2026-11-30T01:56:22Z'
labels:
  - roadmap
  - app
dependencies: []
references:
  - README.md
priority: medium
type: feature
ordinal: 7000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
README.md Roadmap：全局热键 → 麦克风采集 → 插入光标处，去除对 VoiceInk 的依赖。

Qwen3-ASR 为 Apache-2.0，可做成独立产品。GUI 工作主要在 mynah-app 仓库。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 mynah-app 实现全局热键触发录音
- [ ] #2 mynah-app 实现录音后插入到光标处
- [ ] #3 不再依赖 VoiceInk 即可完成系统级听写
<!-- AC:END -->
