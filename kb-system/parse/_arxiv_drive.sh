#!/bin/bash
# A 方案 步骤4 —— 本地驱动:循环增量 pull,直到全部拉回或云机 ALL_DONE。
# 幂等,可随时重启。每轮拉回已完成的,sleep 后再拉。
cd "C:/Users/hrlyf/Desktop/RAG/kb-system"
export DATABASE_URL="postgresql+psycopg://kb:change-me@localhost:5432/kb"
export MINIO_ENDPOINT="localhost:9000"

for round in $(seq 1 50); do
  python -m parse._arxiv_pull 2>&1 | tail -1
  REMAIN=$(docker exec deploy-postgres-1 psql -U kb -d kb -t -A -c "SELECT count(*) FROM documents WHERE source='arxiv' AND status='ingested';" 2>/dev/null)
  DONE_MARK=$(ssh autodl-gpu "grep -c ALL_DONE /root/parse-work/_batch.log" 2>/dev/null)
  echo "[$(date +%H:%M)] round=$round remaining=$REMAIN cloud_all_done=$DONE_MARK"

  if [ "$REMAIN" = "0" ]; then
    echo "===== 全部 arxiv 已 parsed ====="
    break
  fi
  if [ "$DONE_MARK" != "0" ] && [ -n "$DONE_MARK" ]; then
    echo "===== 云机 ALL_DONE,再拉最后一轮 ====="
    python -m parse._arxiv_pull 2>&1 | tail -1
    REMAIN=$(docker exec deploy-postgres-1 psql -U kb -d kb -t -A -c "SELECT count(*) FROM documents WHERE source='arxiv' AND status='ingested';" 2>/dev/null)
    echo "云机跑完,剩余未解析(真失败/无产出)=$REMAIN"
    break
  fi
  sleep 600
done
echo "driver 结束 $(date '+%F %T')"
