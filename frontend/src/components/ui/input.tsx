import * as React from "react";
import { cn } from "@/lib/utils";

/** 文本输入框（登录/管理台表单用）。复用 Slate & Seal 设计语言。 */
export const Input = React.forwardRef<HTMLInputElement, React.InputHTMLAttributes<HTMLInputElement>>(
  ({ className, type = "text", ...props }, ref) => {
    return (
      <input
        ref={ref}
        type={type}
        className={cn(
          "flex h-9 w-full rounded-lg border border-hairline bg-surface-sunken px-3 text-base text-ink",
          "placeholder:text-ink-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus",
          "disabled:cursor-not-allowed disabled:opacity-50",
          className,
        )}
        {...props}
      />
    );
  },
);
Input.displayName = "Input";
