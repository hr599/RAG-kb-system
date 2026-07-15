import { useRef, useState } from "react";
import { FileUp, Lock, Upload } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { useDocuments } from "@/hooks/useDocuments";

/**
 * 上传面板（自服务层 §5 模块 C / §7.5）。can_upload gate（ModeSwitcher 已 gate，这里二次确认）。
 *
 * 设计语言（frontend-design）：印章式按钮、Mono 数据（target_groups chip、密级 Lx 章）。
 * 红线3（投毒面收敛）：acl_groups 默认[上传者组]，仅本人/本组可检索——文案明示。
 * 版本检测（§6.3）：默认按文件名自动算 logical_key；高级选项"指定父文档"→取其 logical_key。
 */

interface Props {
  api: ReturnType<typeof useDocuments>;
  /** 当前用户组（默认 target_groups 用首个组）。 */
  userGroups: string[];
  /** 现有文档（"指定父文档"下拉用）。 */
  docs: { doc_id: string; filename: string | null; version: number }[];
  canUpload: boolean;
}

export function UploadPanel({ api, userGroups, docs, canUpload }: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [targetGroups, setTargetGroups] = useState(
    userGroups[0] ? userGroups[0] : "",
  );
  const [classification, setClassification] = useState(0);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [parentDocId, setParentDocId] = useState("");
  const [rowError, setRowError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  if (!canUpload) {
    return (
      <div className="rounded-card border border-hairline bg-surface p-6">
        <div className="flex items-center gap-2 text-amber">
          <Lock className="h-5 w-5" />
          <p className="font-medium">无上传权限</p>
        </div>
        <p className="mt-2 text-sm text-ink-muted">
          红线3：写入权限=入库权限。联系管理员授予 <span className="font-mono">can_upload</span> 后可上传公开/合成文档到组。
        </p>
      </div>
    );
  }

  const onSubmit = async () => {
    if (!selectedFile) {
      setRowError("请先选择文件");
      return;
    }
    setRowError(null);
    setSuccessMsg(null);
    try {
      const resp = await api.upload(selectedFile, {
        target_groups: targetGroups || undefined,
        classification,
        parent_doc_id: parentDocId || undefined,
      });
      // 版本治理提示（N6）：上传返回 status/version_info
      if (resp.version_info?.is_version) {
        setSuccessMsg(
          `已创建 v${resp.version_info.new_version} 候选版（替换 v${resp.version_info.old_version}）。后台索引完成后自动切为当前版。`,
        );
      } else if (resp.status === "duplicate") {
        setSuccessMsg("文件内容已存在（字节完全相同），未重复入库。");
      } else {
        setSuccessMsg("已上传，后台入库中。可在下方列表查看进度。");
      }
      // 成功后重置
      setSelectedFile(null);
      setParentDocId("");
      setAdvancedOpen(false);
      if (fileRef.current) fileRef.current.value = "";
    } catch (e) {
      setRowError((e as Error).message || "上传失败");
    }
  };

  return (
    <div className="rounded-card border border-hairline bg-surface p-5 shadow-card">
      <h2 className="mb-1 flex items-center gap-2 font-display text-lg text-ink">
        <FileUp className="h-5 w-5" />
        上传文档到组
      </h2>
      <p className="mb-4 font-mono text-xs text-ink-muted">
        公开/合成 PDF · 自动解析路由（数字原生秒级，扫描件走 GPU）· 默认仅本组可检索（红线3）
      </p>

      {/* 文件选择 + 拖拽区 */}
      <div
        onClick={() => fileRef.current?.click()}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          const f = e.dataTransfer.files?.[0];
          if (f) setSelectedFile(f);
        }}
        className="cursor-pointer rounded-md border border-dashed border-hairline bg-surface-sunken px-4 py-6 text-center hover:border-focus"
      >
        <Upload className="mx-auto mb-2 h-6 w-6 text-ink-muted" />
        {selectedFile ? (
          <p className="font-mono text-sm text-ink">{selectedFile.name}</p>
        ) : (
          <p className="text-sm text-ink-muted">
            点击或拖拽文件到此处（PDF / DOCX / TXT / MD）
          </p>
        )}
        <input
          ref={fileRef}
          type="file"
          className="hidden"
          accept=".pdf,.docx,.pptx,.xlsx,.txt,.md,.markdown"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) setSelectedFile(f);
          }}
        />
      </div>

      {/* 表单 */}
      <div className="mt-4 grid grid-cols-2 gap-4">
        <div>
          <label className="mb-1 block font-mono text-xs text-ink-muted">
            目标组（逗号分隔，空=上传者组）
          </label>
          <Input
            value={targetGroups}
            onChange={(e) => setTargetGroups(e.target.value)}
            placeholder={userGroups[0] ?? "grp_xxx"}
            className="font-mono text-sm"
          />
        </div>
        <div>
          <label className="mb-1 block font-mono text-xs text-ink-muted">
            密级
          </label>
          <div className="flex gap-2">
            {[0, 1, 2].map((lv) => (
              <button
                key={lv}
                onClick={() => setClassification(lv)}
                className={
                  "rounded-md border px-3 py-1.5 font-mono text-sm " +
                  (classification === lv
                    ? "border-focus bg-focus/10 text-focus"
                    : "border-hairline text-ink-muted hover:bg-surface-sunken")
                }
              >
                L{lv}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* 高级选项：指定父文档（版本治理 §6.3 显式版本） */}
      <div className="mt-3">
        <button
          onClick={() => setAdvancedOpen((v) => !v)}
          className="font-mono text-xs text-ink-muted underline-offset-2 hover:text-ink hover:underline"
        >
          {advancedOpen ? "▼" : "▶"} 高级：这是某文档的新版本？
        </button>
        {advancedOpen && (
          <div className="mt-2 rounded-md bg-surface-sunken p-3">
            <label className="mb-1 block font-mono text-xs text-ink-muted">
              选择父文档（取其 logical_key，更精确避免同名误判）
            </label>
            {docs.length === 0 ? (
              <p className="text-xs text-ink-muted">暂无可选父文档。</p>
            ) : (
              <select
                value={parentDocId}
                onChange={(e) => setParentDocId(e.target.value)}
                className="w-full rounded-md border border-hairline bg-surface px-3 py-1.5 font-mono text-sm text-ink"
              >
                <option value="">（不指定，按文件名自动检测版本）</option>
                {docs.map((d) => (
                  <option key={d.doc_id} value={d.doc_id}>
                    {d.filename ?? d.doc_id.slice(0, 8)} · v{d.version}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
      </div>

      {/* 权限提示 + 上传按钮 */}
      <div className="mt-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Badge variant="amber">默认仅本组可检索</Badge>
          {targetGroups && (
            <span className="font-mono text-xs text-ink-muted">
              → {targetGroups}
            </span>
          )}
        </div>
        <Button onClick={onSubmit} disabled={api.uploading || !selectedFile}>
          {api.uploading ? "上传中…" : "上传并入库"}
        </Button>
      </div>

      {rowError && (
        <p className="mt-2 font-mono text-xs text-seal">{rowError}</p>
      )}
      {!rowError && successMsg && (
        <p className="mt-2 font-mono text-xs text-verify">{successMsg}</p>
      )}
      {api.error && !rowError && !successMsg && (
        <p className="mt-2 font-mono text-xs text-seal">{api.error}</p>
      )}
    </div>
  );
}
