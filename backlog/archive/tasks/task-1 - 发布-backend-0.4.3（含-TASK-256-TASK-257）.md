---
id: TASK-1
title: 发布 backend 0.4.3（含 TASK-256 / TASK-257）
status: Done
assignee: []
created_date: '2026-11-30T01:55:50Z'
updated_date: '2026-11-30T18:25:04Z'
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
- [x] #1 版本号从 0.4.2 升到 0.4.3，pyproject.toml/CHANGELOG.md/uv.lock 同步
- [x] #2 backend-v0.4.3 tag 已推送，GitHub release 已创建并附 .pkg
- [ ] #3 mynah-app 已同步发布适配 Enhance key 的版本（app 侧事项，本仓库未独立核实；Gin 已整体验收）
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
backend 0.4.3 已发布（2026-12-01，Gin 验收后批准正式发布）。

- release commit 0214355 合入 main 并推送； annotated tag backend-v0.4.3 已推送
- pkg 构建 + 深度签名 + 签名后导入冒烟测试通过（411 MB）
- productsign（Developer ID Installer）+ Apple 公证 Accepted（submission 26b5a5f5-923c-44b6-9445-a044dacab8d6）+ stapler 验证通过
- 签名后 backend-pkg.json 重新生成（sha256 a90e8d37f77b61fac4bfe86f9d523d3d95ab3ecc287156f66c80ca8aca141493）
- R2 mynah-dist 已上传签名 pkg + manifest，线上 https://dl.mynah.ginslife.uk/backend-pkg.json 已切到 0.4.3，pkg 可下载（200，大小一致）
- GitHub Release backend-v0.4.3 已创建并附产物

注：mynah-app 的 Enhance key 适配由 app 侧跟进（Gin 已验收）。
<!-- SECTION:FINAL_SUMMARY:END -->
