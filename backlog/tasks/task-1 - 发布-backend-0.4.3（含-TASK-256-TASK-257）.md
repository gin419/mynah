---
id: TASK-1
title: 发布 backend 0.4.3（含 TASK-256 / TASK-257）
status: In Progress
assignee: []
created_date: '2026-11-30T01:55:50Z'
updated_date: '2026-11-30T02:03:31Z'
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-11-30：已准备发布分支并 merge 进 main。
- pyproject.toml / src/mynah/__init__.py / uv.lock 版本号升至 0.4.3
- CHANGELOG.md 把 Unreleased 安全项归入 [0.4.3] - 2026-11-30
- uv lock --check 通过，1013 个测试通过

剩余步骤：
1. 与 mynah-app 协调同步发布（Enhance key 适配）
2. 打 tag backend-v0.4.3
3. 构建、签名、公证 .pkg
4. 创建 GitHub release 并上传 .pkg / backend-pkg.json
<!-- SECTION:NOTES:END -->
