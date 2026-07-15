import { useCallback, useEffect, useState } from "react";
import { Plus, Trash2, UserCog, Users } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  adminAddGroup,
  adminCreateGroup,
  adminCreateUser,
  adminDeleteGroup,
  adminListGroups,
  adminListUsers,
  adminPatchUser,
  adminRemoveGroup,
} from "@/lib/api";
import type { AppUser, GroupOut } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * 管理台（自服务层 §4.4 / §7.5）。仅 is_admin 可见（ModeSwitcher gate）。
 *
 * - 用户列表：密级章/管理员/上传权/停用，行内操作改密级、授/撤上传权、停用。
 * - 成员编辑：加/移组（⚠ 红线2：移组后该用户查此组文档立即 0 命中）。
 * - 组列表：建/删组。
 */
export function AdminPanel() {
  const [users, setUsers] = useState<AppUser[]>([]);
  const [groups, setGroups] = useState<GroupOut[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [u, g] = await Promise.all([adminListUsers(), adminListGroups()]);
      setUsers(u);
      setGroups(g);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  if (loading) return <p className="font-mono text-sm text-ink-muted">加载管理数据…</p>;
  if (error) return <p className="text-sm text-seal">{error}</p>;

  return (
    <div className="mx-auto max-w-4xl space-y-8">
      <section>
        <h2 className="mb-3 flex items-center gap-2 font-display text-lg text-ink">
          <UserCog className="h-5 w-5" />
          用户管理
        </h2>
        <UserTable users={users} groups={groups} onChange={refresh} />
      </section>
      <section>
        <h2 className="mb-3 flex items-center gap-2 font-display text-lg text-ink">
          <Users className="h-5 w-5" />
          组管理
        </h2>
        <GroupList groups={groups} onChange={refresh} />
      </section>
    </div>
  );
}

// ── 用户表 ──

function UserTable({
  users,
  groups,
  onChange,
}: {
  users: AppUser[];
  groups: GroupOut[];
  onChange: () => void;
}) {
  // 审视 important#3：全局 busy 锁（任一操作进行中时整表禁用），防跨行并发 PATCH 竞态。
  const [busy, setBusy] = useState(false);
  const [showCreate, setShowCreate] = useState(false);

  const patch = async (uid: string, req: Parameters<typeof adminPatchUser>[1]) => {
    if (busy) return;
    setBusy(true);
    try {
      await adminPatchUser(uid, req);
      await onChange();
    } catch (e) {
      alert((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const toggleGroup = async (uid: string, gid: string, inGroup: boolean) => {
    if (busy) return;
    setBusy(true);
    try {
      if (inGroup) await adminRemoveGroup(uid, gid);
      else await adminAddGroup(uid, gid);
      await onChange();
    } catch (e) {
      alert((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-3">
      <Button size="sm" variant="outline" onClick={() => setShowCreate((v) => !v)}>
        <Plus className="h-4 w-4" />
        建号
      </Button>
      {showCreate && <CreateUserForm groups={groups} onDone={() => { setShowCreate(false); void onChange(); }} />}

      <div className="overflow-x-auto rounded-card border border-hairline">
        <table className="w-full text-sm">
          <thead className="bg-surface-sunken font-mono text-xs text-ink-muted">
            <tr>
              <th className="px-3 py-2 text-left">用户</th>
              <th className="px-3 py-2 text-left">密级</th>
              <th className="px-3 py-2 text-left">标志</th>
              <th className="px-3 py-2 text-left">组（点击切换）</th>
            </tr>
          </thead>
          <tbody>
            {users.map((u) => (
              <tr key={u.user_id} className="border-t border-hairline">
                <td className="px-3 py-2">
                  <p className="text-ink">{u.display_name ?? u.user_id}</p>
                  <p className="font-mono text-xs text-ink-muted">{u.email}</p>
                  {u.disabled && <Badge variant="seal" className="mt-0.5">已停用</Badge>}
                </td>
                <td className="px-3 py-2">
                  <select
                    value={u.clearance}
                    disabled={busy}
                    onChange={(e) => void patch(u.user_id, { clearance: Number(e.target.value) })}
                    className="rounded-md border border-hairline bg-surface px-2 py-1 font-mono text-xs"
                  >
                    <option value={0}>L0</option>
                    <option value={1}>L1</option>
                    <option value={2}>L2</option>
                  </select>
                </td>
                <td className="px-3 py-2">
                  <div className="flex flex-col gap-1">
                    <label className="flex items-center gap-1 text-xs">
                      <input
                        type="checkbox"
                        checked={u.is_admin}
                        disabled={busy}
                        onChange={(e) => void patch(u.user_id, { is_admin: e.target.checked })}
                      />
                      管理员
                    </label>
                    <label className="flex items-center gap-1 text-xs">
                      <input
                        type="checkbox"
                        checked={u.can_upload}
                        disabled={busy}
                        onChange={(e) => void patch(u.user_id, { can_upload: e.target.checked })}
                      />
                      可上传
                    </label>
                    <label className="flex items-center gap-1 text-xs">
                      <input
                        type="checkbox"
                        checked={u.disabled}
                        disabled={busy}
                        onChange={(e) => void patch(u.user_id, { disabled: e.target.checked })}
                      />
                      停用
                    </label>
                  </div>
                </td>
                <td className="px-3 py-2">
                  <div className="flex flex-wrap gap-1">
                    {groups.map((g) => {
                      const inGroup = u.groups.includes(g.group_id);
                      return (
                        <button
                          key={g.group_id}
                          disabled={busy}
                          onClick={() => void toggleGroup(u.user_id, g.group_id, inGroup)}
                          className={cn(
                            "rounded-md border px-1.5 py-0.5 font-mono text-xs",
                            inGroup
                              ? "border-verify/40 bg-verify/10 text-verify"
                              : "border-hairline text-ink-muted hover:bg-surface-sunken",
                          )}
                          title={inGroup ? `移出 ${g.group_id}` : `加入 ${g.group_id}`}
                        >
                          {g.group_id}
                        </button>
                      );
                    })}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="font-mono text-xs text-amber">
        ⚠ 移出组即时生效（红线2）：该用户下一请求查此组文档立即 0 命中。
      </p>
    </div>
  );
}

function CreateUserForm({
  groups,
  onDone,
}: {
  groups: GroupOut[];
  onDone: () => void;
}) {
  const [form, setForm] = useState({
    user_id: "",
    email: "",
    display_name: "",
    password: "",
    clearance: 0,
  });
  const [pickedGroups, setPickedGroups] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      await adminCreateUser({
        user_id: form.user_id,
        email: form.email,
        ...(form.display_name ? { display_name: form.display_name } : {}),
        password: form.password,
        clearance: form.clearance,
        groups: pickedGroups,
      });
      onDone();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-2 rounded-card border border-hairline bg-surface p-4">
      <div className="grid grid-cols-2 gap-2">
        <Input placeholder="user_id" value={form.user_id} onChange={(e) => setForm({ ...form, user_id: e.target.value })} />
        <Input placeholder="email" type="email" value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} />
        <Input placeholder="显示名（可选）" value={form.display_name} onChange={(e) => setForm({ ...form, display_name: e.target.value })} />
        <Input placeholder="密码" type="password" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="font-mono text-xs text-ink-muted">密级</span>
        <select
          value={form.clearance}
          onChange={(e) => setForm({ ...form, clearance: Number(e.target.value) })}
          className="rounded-md border border-hairline bg-surface px-2 py-1 font-mono text-xs"
        >
          <option value={0}>L0</option>
          <option value={1}>L1</option>
          <option value={2}>L2</option>
        </select>
        <span className="font-mono text-xs text-ink-muted">组</span>
        {groups.map((g) => (
          <label key={g.group_id} className="flex items-center gap-1 font-mono text-xs">
            <input
              type="checkbox"
              checked={pickedGroups.includes(g.group_id)}
              onChange={(e) =>
                setPickedGroups((cur) =>
                  e.target.checked ? [...cur, g.group_id] : cur.filter((x) => x !== g.group_id),
                )
              }
            />
            {g.group_id}
          </label>
        ))}
      </div>
      {error && <p className="text-sm text-seal">{error}</p>}
      <Button size="sm" disabled={busy || !form.user_id || !form.email || !form.password} onClick={() => void submit()}>
        {busy ? "创建中…" : "创建"}
      </Button>
    </div>
  );
}

// ── 组列表 ──

function GroupList({ groups, onChange }: { groups: GroupOut[]; onChange: () => void }) {
  const [gid, setGid] = useState("");
  const [gname, setGname] = useState("");
  const [busy, setBusy] = useState(false);

  const create = async () => {
    setBusy(true);
    try {
      await adminCreateGroup({ group_id: gid, name: gname });
      setGid("");
      setGname("");
      await onChange();
    } catch (e) {
      alert((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const del = async (id: string) => {
    if (!confirm(`删除组 ${id}？同时移除所有用户的该组归属。`)) return;
    try {
      await adminDeleteGroup(id);
      await onChange();
    } catch (e) {
      alert((e as Error).message);
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <Input placeholder="group_id（如 grp_sales）" value={gid} onChange={(e) => setGid(e.target.value)} className="w-48" />
        <Input placeholder="名称" value={gname} onChange={(e) => setGname(e.target.value)} className="w-32" />
        <Button size="sm" variant="outline" disabled={busy || !gid || !gname} onClick={() => void create()}>
          <Plus className="h-4 w-4" />
          建组
        </Button>
      </div>
      <div className="space-y-1">
        {groups.map((g) => (
          <div key={g.group_id} className="flex items-center justify-between rounded-md border border-hairline px-3 py-1.5">
            <div>
              <span className="font-mono text-sm text-ink">{g.group_id}</span>
              <span className="ml-2 text-sm text-ink-muted">{g.name}</span>
            </div>
            <button onClick={() => void del(g.group_id)} className="text-seal hover:bg-seal/10 rounded p-1" aria-label={`删除 ${g.group_id}`}>
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
