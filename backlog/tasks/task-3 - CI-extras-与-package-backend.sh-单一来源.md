---
id: TASK-3
title: CI extras 与 package-backend.sh 单一来源
status: Done
assignee: []
created_date: '2026-11-30T01:55:53Z'
updated_date: '2026-11-30T02:00:41Z'
labels:
  - ci
  - packaging
dependencies: []
references:
  - .github/workflows/ci.yml
  - scripts/package-backend.sh
  - tests/test_package_extras.py
priority: medium
type: chore
ordinal: 3000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
DECISIONS.md §14 指出：.github/workflows/ci.yml 与 scripts/package-backend.sh 各自写死 --extra diarize --extra fire，容易漂移。应让两边读同一个来源。

当前由 tests/test_package_extras.py 做一致性检查，但配置仍重复。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 CI 与 package-backend.sh 的 extras 来自同一个单一来源（如 package-backend.sh 导出或单独配置文件）
- [ ] #2 tests/test_package_extras.py 仍通过，且未来改 extras 只需改一处
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
已完成。CI 的 install 和 pytest 步骤现在从 scripts/package-backend.sh 的 PKG_EXTRAS 派生 --extra 参数，不再硬编码。test_package_extras.py 已更新为禁止 CI 硬编码 extras。全部 1013 个测试通过。

提交：d47d1a1（feature/task-3-ci-extras-single-source），已 merge 进 main。
<!-- SECTION:FINAL_SUMMARY:END -->
