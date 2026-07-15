import { FileX, Lock, RefreshCw, Shield, ShieldAlert } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import type { DeniedReason } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * 拒答/拦截章（frontend-design §3.5）—— 把安全能力可视化。
 * 用"盖章"隐喻（4px 方框 + 1px 描边 + Mono 小标签）。role="status"（无障碍）。
 *
 * 文案原则：active voice，界面口吻；不道歉、不含糊；说清"发生了什么 + 怎么办"。
 * 按钮 = 结果动词（重试 / 申请访问）。
 *
 * refused 的 ACL 收窄靠结构化字段 truncated_by_acl 判断（F1/F2，不靠 answer 文本匹配）。
 */
interface StampSpec {
  label: string;
  text: string;
  icon: LucideIcon;
  /** 章的语义色 */
  tone: "neutral" | "amber" | "seal" | "orange";
}

function specFor(reason: DeniedReason, truncatedByAcl: boolean): StampSpec {
  switch (reason) {
    case "injection_blocked":
      return {
        label: "已拦截",
        text: "该请求包含疑似操纵系统的指令，已拦截。",
        icon: Shield,
        tone: "seal",
      };
    case "output_blocked":
      return {
        label: "未通过审查",
        text: "生成的回答未通过安全审查，已拦截。",
        icon: ShieldAlert,
        tone: "seal",
      };
    case "generation_unavailable":
    case "retrieval_unavailable":
      return {
        label: "暂不可用",
        text: "检索/生成服务暂时不可用。",
        icon: RefreshCw,
        tone: "orange",
      };
    case "refused":
    default:
      // 结构化子因 truncated_by_acl 区分"权限受限"vs"真无内容"（F1/F2）
      return truncatedByAcl
        ? {
            label: "权限受限",
            text: "知识库有相关内容，但超出你的部门权限范围。联系管理员可申请扩大访问。",
            icon: Lock,
            tone: "amber",
          }
        : {
            label: "无记录",
            text: "知识库中没有与该问题相关的内容。",
            icon: FileX,
            tone: "neutral",
          };
  }
}

const toneRing: Record<StampSpec["tone"], string> = {
  neutral: "border-ink-muted text-ink-muted",
  amber: "border-amber text-amber",
  seal: "border-seal text-seal",
  orange: "border-amber text-amber",
};

export function VerdictStamp({
  reason,
  truncatedByAcl = false,
  onRetry,
}: {
  reason: DeniedReason;
  /** 结构化子因：refused 时区分"权限受限"vs"真无内容"（F1/F2，不再靠 answer 文本匹配）。 */
  truncatedByAcl?: boolean;
  onRetry?: () => void;
}) {
  const spec = specFor(reason, truncatedByAcl);
  const Icon = spec.icon;
  const retryable = reason === "generation_unavailable" || reason === "retrieval_unavailable";

  return (
    <div role="status" className="flex items-start gap-3 py-2">
      <span
        className={cn(
          "inline-flex shrink-0 items-center gap-1 rounded-seal border bg-surface px-2 py-1 font-mono text-xs uppercase tracking-wide",
          toneRing[spec.tone],
        )}
      >
        <Icon className="h-3.5 w-3.5" />
        {spec.label}
      </span>
      <div className="flex flex-col gap-2">
        <p className="text-sm text-ink">{spec.text}</p>
        {retryable && onRetry && (
          <Button size="sm" variant="outline" onClick={onRetry} className="w-fit">
            <RefreshCw className="h-3.5 w-3.5" />
            重试
          </Button>
        )}
      </div>
    </div>
  );
}
