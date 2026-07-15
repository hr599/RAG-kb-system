/**
 * 引用编号解析（对齐后端 gen/verify.py 的 _expand_refs）。
 *
 * 支持：'1' → [1]；'1,2' → [1,2]；'1-3' → [1,2,3]；'1，2' → [1,2]（中文逗号）。
 * 去重保序。负数/乱序区间安全（如 '3-1' → [3,2,1]）。
 *
 * 前端用这个解析 [n] 徽章，与后端 verify 展开后的 refs 对齐——否则页内两处编号不一致。
 */
export function expandRefs(group: string): number[] {
  const nums: number[] = [];
  for (const raw of group.split(/[,，]/)) {
    const part = raw.trim();
    if (!part) continue;
    if (part.includes("-")) {
      const bounds = part.split("-");
      if (bounds.length === 2 && bounds.every((b) => /^\d+$/.test(b.trim()))) {
        const lo = Number(bounds[0].trim());
        const hi = Number(bounds[1].trim());
        if (lo <= hi) {
          for (let i = lo; i <= hi; i++) nums.push(i);
        } else {
          for (let i = lo; i >= hi; i--) nums.push(i);
        }
      }
      continue;
    }
    if (/^\d+$/.test(part)) nums.push(Number(part));
  }
  const seen = new Set<number>();
  const uniq: number[] = [];
  for (const n of nums) {
    if (!seen.has(n)) {
      seen.add(n);
      uniq.push(n);
    }
  }
  return uniq;
}
