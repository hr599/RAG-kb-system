#!/bin/bash
cd "C:/Users/hrlyf/Desktop/RAG/kb-system"
export DATABASE_URL="postgresql+psycopg://kb:change-me@localhost:5432/kb"
export MINIO_ENDPOINT="localhost:9000"

while true; do
  REMAINING=$(docker exec deploy-postgres-1 psql -U kb -d kb -t -c "SELECT count(*) FROM documents WHERE source='arxiv' AND status='ingested';" 2>/dev/null | tr -d '[:space:]')
  PARSED=$(docker exec deploy-postgres-1 psql -U kb -d kb -t -c "SELECT count(*) FROM documents WHERE source='arxiv' AND status='parsed';" 2>/dev/null | tr -d '[:space:]')
  echo "[$(date +%H:%M)] remaining=$REMAINING parsed=$PARSED"
  if [ "$REMAINING" = "0" ] || [ -z "$REMAINING" ]; then
    echo "全部完成!"
    break
  fi
  # 每次跑6份(约7分钟,在超时前完成)
  python -m parse.cli --batch --source arxiv --limit 6 2>&1 | tail -1
done
