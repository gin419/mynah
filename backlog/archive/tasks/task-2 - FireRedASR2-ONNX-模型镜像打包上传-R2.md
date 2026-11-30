---
id: TASK-2
title: FireRedASR2 ONNX 模型镜像打包上传 R2
status: Done
assignee: []
created_date: '2026-11-30T01:55:51Z'
updated_date: '2026-11-30T02:49:23Z'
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
- [x] #1 pack_mirror.py 已把 FireRedASR2-AED ONNX 模型打包并上传到 R2
- [x] #2 mynah models download fireredasr2-aed 在镜像源下可成功下载
<!-- AC:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
无需上传：镜像已存在于 R2（2026-10-18 与 TASK-162 同期上传，DECISIONS §21 的「未做」记录过时）。

2026-11-30 实测验证：
- manifest.json 已有 fireredasr2-aed 条目（file/sha256/bytes/license/attribution 齐全）
- 全量下载 836,920,116 字节，sha256 5f575f81c9f0618a5f26abbbd409878c9245f02d82d4f252468cfe829e87be87 与 manifest 逐字符一致
- tarball 单一顶层 models--csukuangfj2--sherpa-onnx-fire-red-asr2-zh_en-int8-2026-02-26/（35 个文件），符合 download_from_mirror 预期
- 端到端：隔离 MYNAH_HOME=/tmp/mynah-mirror-test（config source="mirror"）下 `mynah models download fireredasr2-aed` 输出 "via mirror..." 并成功完成；临时目录已清理

DECISIONS.md §21 已更正。
<!-- SECTION:FINAL_SUMMARY:END -->
