#!/usr/bin/env bash
# M4 价值验收批跑：per-type golden 顺序过 run_eval（避免 TEI 单 GPU 并发争用）。
# 结果各写一个 .out，末尾汇总。真跑连本机 8 服务栈。
set -u
cd "$(dirname "$0")/.."
source .env.hostrun
OUT=eval/_accept_out
mkdir -p "$OUT"

run() {
  local name="$1"; shift
  echo "=== RUN $name : $* ===" | tee "$OUT/$name.out"
  uv run python -m eval.run_eval "$@" --k 10 >>"$OUT/$name.out" 2>&1
  echo "exit=$? ($name)" | tee -a "$OUT/$name.out"
  # 只回显结果行/门禁行
  grep -E '评估结果|门禁' "$OUT/$name.out" | tail -3
}

run information --golden eval/golden/_bytype/information.jsonl
run table       --golden eval/golden/_bytype/table.jsonl
run navigation  --golden eval/golden/_bytype/navigation.jsonl
run semantic_base --golden eval/golden/_bytype/semantic.jsonl
run semantic_hyde --golden eval/golden/_bytype/semantic.jsonl --hyde
run grep        --golden eval/golden/grep_smoke.jsonl

echo "=== ALL DONE ==="
grep -hE '评估结果' "$OUT"/*.out
