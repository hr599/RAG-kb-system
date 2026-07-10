#!/bin/bash
# A 方案 步骤2 —— 云机侧 MinerU 批处理 runner(nohup 常驻,和本地会话解耦)。
# 按 arxiv_ids.txt 清单逐份跑,已有产出跳过,每份 timeout 900s 兜底。
# 进度写 _batch.log;全部完成写 ALL_DONE 标记行。
set -u
cd /root/parse-work

LOG=/root/parse-work/_batch.log
IDS=/root/parse-work/arxiv_ids.txt

echo "===== BATCH START $(date '+%F %T') =====" >> "$LOG"
total=$(wc -l < "$IDS")
n=0
ok=0
skip=0
fail=0

while IFS= read -r id; do
  [ -z "$id" ] && continue
  n=$((n+1))
  out="out_${id}"
  # 已有 .md 产出则跳过(断点续)。MinerU 3.x 产出在 out/{id}/auto/{id}.md,需递归查
  if find "$out" -name '*.md' 2>/dev/null | grep -q .; then
    skip=$((skip+1))
    echo "[$n/$total] SKIP $id (已有产出) $(date '+%T')" >> "$LOG"
    continue
  fi
  echo "[$n/$total] RUN $id $(date '+%T')" >> "$LOG"
  rm -rf "$out"
  timeout 900 bash -lc "mineru -p ${id}.pdf -o ${out} -m auto -b pipeline" >> "$LOG" 2>&1
  rc=$?
  if find "$out" -name '*.md' 2>/dev/null | grep -q .; then
    ok=$((ok+1))
    echo "[$n/$total] DONE $id rc=$rc $(date '+%T')" >> "$LOG"
  else
    fail=$((fail+1))
    echo "[$n/$total] FAIL $id rc=$rc (无 .md 产出) $(date '+%T')" >> "$LOG"
  fi
done < "$IDS"

echo "===== ALL_DONE total=$total ok=$ok skip=$skip fail=$fail $(date '+%F %T') =====" >> "$LOG"
