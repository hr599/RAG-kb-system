#!/usr/bin/env bash
# Milvus 向量分批重建 + 批间降温启动器（笔记本过热保护友好）。
#
# 背景：i5-13500H 笔记本全量 26 万 chunk 一口气 embed 会持续满载触发过热断电。
# 重建切成小批（每批 N 篇未完成的 doc），批间 sleep 降温；分批 + 降温 + 续传逻辑全在
# `index._milvus_rebuild --loop` 里（**单个 python 进程**内部循环，不用 bash 循环——
# bash 循环被 kill 后子壳会残留、重生 python，踩过坑，2026-07-13）。
#
# 续传：checkpoint 文件（.milvus_rebuild.ckpt）记已完成 doc_id。中途热关机/中断后
# 重跑本脚本即从断点继续，不重复灌。
#
# 用法：
#   ./_rebuild_batched.sh                          # 默认 BATCH=30 COOLDOWN=180
#   BATCH=25 COOLDOWN=240 ./_rebuild_batched.sh    # 更保守
#   nohup ./_rebuild_batched.sh > _rebuild.log 2>&1 &   # 后台
set -uo pipefail

cd /c/Users/hrlyf/Desktop/RAG/kb-system || exit 1

set -a
export POSTGRES_HOST=localhost
export DATABASE_URL="postgresql+psycopg://kb:change-me@localhost:5432/kb"
export MILVUS_HOST=localhost
export TEI_EMBED_URL="http://localhost:8080"
export MINIO_ENDPOINT="localhost:9000"
export PYTHONPATH=/c/Users/hrlyf/Desktop/RAG/kb-system
export PYTHONUNBUFFERED=1
set +a

BATCH="${BATCH:-30}"
COOLDOWN="${COOLDOWN:-180}"

echo "[$(date '+%F %T')] 启动 --loop 重建：BATCH=$BATCH COOLDOWN=${COOLDOWN}s（续传，checkpoint=.milvus_rebuild.ckpt）"
exec ./.venv/Scripts/python.exe -u -m index._milvus_rebuild --loop --doc-batch "$BATCH" --cooldown "$COOLDOWN"
