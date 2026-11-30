---
id: TASK-3
title: CI extras 与 package-backend.sh 单一来源
status: In Progress
assignee: []
created_date: '2026-11-30T01:55:53Z'
updated_date: '2026-11-30T01:57:48Z'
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
