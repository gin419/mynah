---
id: TASK-2
title: FireRedASR2 ONNX 模型镜像打包上传 R2
status: To Do
assignee: []
created_date: '2026-11-30T01:55:51Z'
labels:
  - models
  - mirror
dependencies: []
references:
  - scripts/pack_mirror.py
  - DECISIONS.md
priority: medium
type: task
ordinal: 2000
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
DECISIONS.md §21 明确「未做」：csukuangfj2/sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26 需要打包上传到 R2，否则 FireRedASR2-AED 引擎无法走镜像下载，中国网络用户只能回退 HF。

涉及 scripts/pack_mirror.py 与 R2 上传流程。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 pack_mirror.py 已把 FireRedASR2-AED ONNX 模型打包并上传到 R2
- [ ] #2 mynah models download fireredasr2-aed 在镜像源下可成功下载
<!-- AC:END -->
