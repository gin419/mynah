---
id: TASK-1
title: 发布 backend 0.4.3（含 TASK-256 / TASK-257）
status: In Progress
assignee: []
created_date: '2026-11-30T01:55:50Z'
updated_date: '2026-11-30T02:01:53Z'
labels:
  - release
  - security
dependencies: []
references:
  - CHANGELOG.md
  - DECISIONS.md
priority: high
type: task
ordinal: 1000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
代码已进 main：API key 改走 MYNAH_API_KEY 环境变量（TASK-256），Enhance :8767 强制鉴权（TASK-257）。需要打 tag、构建 .pkg、发布 release。

依赖：需与 mynah-app 同步发布，旧 app 调 Enhance 不带 key 会 401。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 版本号从 0.4.2 升到 0.4.3，pyproject.toml/CHANGELOG.md/uv.lock 同步
- [ ] #2 backend-v0.4.3 tag 已推送，GitHub release 已创建并附 .pkg
- [ ] #3 mynah-app 已同步发布适配 Enhance key 的版本
<!-- AC:END -->
