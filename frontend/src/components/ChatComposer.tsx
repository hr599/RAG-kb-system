import { ArrowRight } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";

/**
 * 输入框：Enter 发送、Shift+Enter 换行。流式中禁用。
 */
export function ChatComposer({
  onSend,
  disabled,
  placeholder = "向卷宗提问……",
}: {
  onSend: (query: string) => void;
  disabled?: boolean;
  placeholder?: string;
}) {
  const [value, setValue] = useState("");

  const submit = () => {
    const q = value.trim();
    if (!q || disabled) return;
    onSend(q);
    setValue("");
  };

  return (
    <div className="flex items-center gap-2 rounded-card border border-hairline bg-surface-sunken px-3 py-2">
      <textarea
        className="max-h-40 min-h-[1.6em] flex-1 resize-none bg-transparent text-base text-ink outline-none placeholder:text-ink-muted"
        rows={1}
        value={value}
        placeholder={placeholder}
        disabled={disabled}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          }
        }}
        aria-label="向卷宗提问"
      />
      <Button
        size="icon"
        variant="default"
        onClick={submit}
        disabled={disabled || !value.trim()}
        aria-label="发送"
      >
        <ArrowRight className="h-4 w-4" />
      </Button>
    </div>
  );
}
