import { useEffect, useState } from 'react'
import { api } from '../../api/client'
import type { HermesSyncStatusDTO, SandboxStateSnapshotDTO } from '../../api/types'
import { getErrorMessage } from '../../utils/errorUtils'
import { BookOpenIcon, CloseIcon, RefreshIcon, ShieldCheckIcon, SparklesIcon } from '../ui/AppIcons'
import { InPlaceDialog } from '../ui/Modal'

interface ManagerMemoryDrawerProps {
  isOpen: boolean
  onClose: () => void
  onQuickCommand?: (command: string) => void
  refreshTrigger?: number
}

export default function ManagerMemoryDrawer({
  isOpen,
  onClose,
  onQuickCommand,
  refreshTrigger = 0,
}: ManagerMemoryDrawerProps) {
  const [snapshot, setSnapshot] = useState<SandboxStateSnapshotDTO | null>(null)
  const [syncStatus, setSyncStatus] = useState<HermesSyncStatusDTO | null>(null)
  const [isSyncing, setIsSyncing] = useState(false)
  const [syncMsg, setSyncMsg] = useState<string | null>(null)
  const [promotingSkill, setPromotingSkill] = useState<string | null>(null)
  const [promoteMsg, setPromoteMsg] = useState<string | null>(null)
  const [expandedMemory, setExpandedMemory] = useState<string | null>(null)
  const [expandedSkill, setExpandedSkill] = useState<string | null>(null)

  useEffect(() => {
    if (!isOpen) return

    api.getSandboxState().then(setSnapshot).catch(() => {})
    api.getHermesSyncStatus().then(setSyncStatus).catch(() => {})
  }, [isOpen, refreshTrigger])

  if (!isOpen) return null

  async function handleTriggerSync() {
    setIsSyncing(true)
    setSyncMsg(null)
    try {
      const res = await api.triggerHermesSync()
      setSyncMsg(res.success ? 'อัปเดตตามต้นน้ำสำเร็จ' : `ข้อผิดพลาด: ${res.output}`)
      const updated = await api.getHermesSyncStatus()
      setSyncStatus(updated)
    } catch (err: unknown) {
      setSyncMsg(getErrorMessage(err, 'เกิดข้อผิดพลาดในการดึงอัปเดต'))
    } finally {
      setIsSyncing(false)
    }
  }

  async function handlePromoteSkill(skillName: string) {
    setPromotingSkill(skillName)
    setPromoteMsg(null)
    try {
      const res = await api.promoteSandboxSkill(skillName)
      setPromoteMsg(res.message || 'อนุมัติเปิดใช้งานสกิลสำเร็จ')
      const updated = await api.getSandboxState()
      setSnapshot(updated)
    } catch (err: unknown) {
      setPromoteMsg(getErrorMessage(err, 'ไม่สามารถอนุมัติสกิลได้'))
    } finally {
      setPromotingSkill(null)
    }
  }

  return (
    <InPlaceDialog
      titleId="manager-memory-drawer-title"
      onClose={onClose}
      wrapperClassName="animate-fade-in fixed inset-0 z-50 flex justify-end"
      backdropClassName="absolute inset-0 bg-sky-950/20 backdrop-blur-sm"
      panelClassName="h-full w-full max-w-md border-l border-sky-200 bg-panel p-6 shadow-2xl backdrop-blur-2xl animate-drawer-in flex flex-col custom-scrollbar overflow-y-auto"
    >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-sky-100 pb-4">
          <div className="flex items-center gap-2">
            <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-sky-100 text-sky-800 font-bold">
              <ShieldCheckIcon className="h-4 w-4" />
            </span>
            <div>
              <h3 id="manager-memory-drawer-title" className="text-sm font-bold text-sky-950">Hermes Sandbox & Memory</h3>
              <p className="text-[11px] text-slate-500">พื้นที่ความจำและวิวัฒนาการเฉพาะของ Manager</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="ปิดหน้าต่าง"
            className="rounded-xl p-2 text-slate-500 hover:bg-sky-50 hover:text-sky-900"
          >
            <CloseIcon className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-6 space-y-6 flex-1">
          {/* Hermes Agent Upstream Status */}
          <div className="rounded-2xl border border-sky-100 bg-surface p-4 shadow-sm">
            <div className="flex items-center justify-between mb-3">
              <span className="inline-flex items-center gap-1.5 text-xs font-bold text-sky-900">
                <RefreshIcon className="h-3.5 w-3.5 text-section-accent" />
                <span>NousResearch/hermes-agent</span>
              </span>
              {syncStatus?.has_updates ? (
                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                  มีอัปเดตใหม่ ({syncStatus.upstream_commit})
                </span>
              ) : (
                <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-semibold text-emerald-800">
                  Isolated Clone
                </span>
              )}
            </div>

            <div className="space-y-1.5 text-xs text-slate-600">
              <div className="flex justify-between">
                <span>Commit ล่าสุด:</span>
                <code className="font-mono font-medium text-sky-800">
                  {syncStatus?.current_commit || 'กำลังโหลด...'}
                </code>
              </div>
              <div className="flex justify-between">
                <span>โฟลเดอร์รัน:</span>
                <code className="font-mono text-slate-500">services/hermes_agent/</code>
              </div>
            </div>

            <div className="mt-4 pt-3 border-t border-sky-100/60 flex items-center justify-between">
              <button
                type="button"
                disabled={isSyncing}
                onClick={handleTriggerSync}
                className="rounded-xl bg-white border border-sky-200 px-3 py-1.5 text-xs font-medium text-sky-700 shadow-sm hover:bg-sky-50 hover:text-sky-900 transition-colors disabled:opacity-50"
              >
                {isSyncing ? 'กำลังตรวจสอบ...' : 'ดึงอัปเดตต้นน้ำ (git pull)'}
              </button>
              {syncMsg && <span className="text-[11px] text-sky-800 font-medium">{syncMsg}</span>}
            </div>
          </div>

          {/* Dual Memory Files */}
          <div className="rounded-2xl border border-sky-100 bg-surface p-4 shadow-sm">
            <h4 className="text-xs font-bold text-sky-900 mb-2">🧠 ความจำระยะยาว (manager_sandbox/memory/)</h4>
            <div className="space-y-2">
              {snapshot?.memory_previews && snapshot.memory_previews.length > 0 ? (
                snapshot.memory_previews.map((mem) => {
                  const isExp = expandedMemory === mem.filename
                  return (
                    <div
                      key={mem.filename}
                      className="rounded-xl border border-sky-100 bg-white p-2.5 text-xs"
                    >
                      <button
                        type="button"
                        onClick={() => setExpandedMemory(isExp ? null : mem.filename)}
                        className="flex w-full items-center justify-between text-left"
                      >
                        <span className="font-medium text-sky-950">📄 {mem.filename}</span>
                        <span className="text-[11px] text-slate-500">
                          {mem.char_count}/{mem.char_limit} chars {isExp ? '▲' : '▼'}
                        </span>
                      </button>
                      {isExp && (
                        <pre className="mt-2 max-h-40 overflow-y-auto whitespace-pre-wrap rounded-lg bg-sky-50/60 p-2 font-mono text-[11px] text-slate-700">
                          {mem.preview?.trim() || '(ว่าง)'}
                        </pre>
                      )}
                    </div>
                  )
                })
              ) : snapshot?.memory_files && snapshot.memory_files.length > 0 ? (
                snapshot.memory_files.map((file) => (
                  <div
                    key={file}
                    className="flex items-center justify-between rounded-xl border border-sky-100 bg-white p-2.5 text-xs"
                  >
                    <span className="font-medium text-sky-950">📄 {file}</span>
                    <span className="text-[11px] text-slate-500">Sanitized</span>
                  </div>
                ))
              ) : (
                <p className="text-xs text-slate-500 italic">ยังไม่มีไฟล์ความจำที่บันทึก</p>
              )}
            </div>
          </div>

          {/* Quarantined Skills Pending Review */}
          {snapshot?.quarantined_skills && snapshot.quarantined_skills.length > 0 && (
            <div className="rounded-2xl border border-amber-200/80 bg-amber-50/50 p-4 shadow-sm">
              <div className="flex items-center justify-between mb-2">
                <h4 className="text-xs font-bold text-amber-900">🛡️ สกิลรอตรวจสอบความปลอดภัย (_quarantine)</h4>
                <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                  {snapshot.quarantined_skills.length} รายการ
                </span>
              </div>
              <div className="space-y-2">
                {snapshot.quarantined_skills.map((skill) => (
                  <div
                    key={skill.name}
                    className="flex items-center justify-between rounded-xl border border-amber-200 bg-white p-2.5 text-xs"
                  >
                    <div className="flex-1 min-w-0 pr-2">
                      <div className="font-semibold text-sky-950">📦 {skill.name}</div>
                      <div className="text-[11px] text-slate-500 truncate">{skill.description}</div>
                    </div>
                    <button
                      type="button"
                      disabled={promotingSkill === skill.name}
                      onClick={() => handlePromoteSkill(skill.name)}
                      className="shrink-0 rounded-lg bg-emerald-50 border border-emerald-200 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 shadow-sm hover:bg-emerald-100 transition-colors disabled:opacity-50"
                    >
                      {promotingSkill === skill.name ? 'กำลังอนุมัติ...' : 'อนุมัติ (Promote)'}
                    </button>
                  </div>
                ))}
              </div>
              {promoteMsg && <div className="mt-2 text-[11px] text-emerald-800 font-medium">{promoteMsg}</div>}
            </div>
          )}

          {/* Active Skills */}
          <div className="rounded-2xl border border-sky-100 bg-surface p-4 shadow-sm">
            <h4 className="flex items-center gap-1.5 text-xs font-bold text-sky-900 mb-2">
              <BookOpenIcon className="h-3.5 w-3.5 text-section-accent" />
              <span>สกิลที่เปิดใช้งาน (manager_sandbox/skills/)</span>
            </h4>
            <div className="space-y-2">
              {snapshot?.active_skills && snapshot.active_skills.length > 0 ? (
                snapshot.active_skills.map((skill) => {
                  const isExp = expandedSkill === skill.name
                  return (
                    <div
                      key={skill.name}
                      className="rounded-xl border border-sky-100 bg-white p-2.5 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <button
                          type="button"
                          onClick={() => setExpandedSkill(isExp ? null : skill.name)}
                          className="flex items-center gap-1.5 font-medium text-sky-950 text-left min-w-0"
                        >
                          <SparklesIcon className="h-3.5 w-3.5 text-sky-500 shrink-0" />
                          <span className="truncate">{skill.name}</span>
                          {skill.pinned && (
                            <span className="rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-semibold text-sky-700">
                              PIN
                            </span>
                          )}
                          {skill.state === 'stale' && (
                            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                              Stale
                            </span>
                          )}
                        </button>
                        {(skill.use_count || skill.view_count || skill.patch_count) ? (
                          <span className="text-[10px] text-slate-400 shrink-0">
                            u:{skill.use_count ?? 0} v:{skill.view_count ?? 0} p:{skill.patch_count ?? 0}
                          </span>
                        ) : null}
                      </div>
                      <div className="mt-0.5 text-[11px] text-slate-500 line-clamp-1">{skill.description}</div>
                      {skill.scripts && skill.scripts.length > 0 && (
                        <div className="mt-1.5 flex flex-wrap gap-1">
                          {skill.scripts.map((sc) => (
                            <span key={sc} className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                              scripts/{sc}
                            </span>
                          ))}
                        </div>
                      )}
                      {isExp && (
                        <div className="mt-2 space-y-2 border-t border-sky-100 pt-2">
                          {skill.content_preview && (
                            <pre className="max-h-36 overflow-y-auto whitespace-pre-wrap rounded-lg bg-sky-50/50 p-2 font-mono text-[11px] text-slate-700">
                              {skill.content_preview}
                            </pre>
                          )}
                          {onQuickCommand && (
                            <div className="flex flex-wrap gap-1.5">
                              <button
                                type="button"
                                onClick={() => {
                                  onQuickCommand(`/${skill.name}`)
                                  onClose()
                                }}
                                className="rounded-lg border border-sky-200 bg-sky-50 px-2 py-0.5 text-[11px] font-medium text-sky-800 hover:bg-sky-100"
                              >
                                ▶ เรียกใช้สกิล
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  onQuickCommand(`${skill.pinned ? '/unpin' : '/pin'} ${skill.name}`)
                                  onClose()
                                }}
                                className="rounded-lg border border-slate-200 bg-white px-2 py-0.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                              >
                                {skill.pinned ? '📌 เลิกปักหมุด' : '📌 ปักหมุดถาวร'}
                              </button>
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )
                })
              ) : (
                <p className="text-xs text-slate-500 italic">ไม่มีสกิลเพิ่มเติมในขณะนี้</p>
              )}
            </div>
          </div>

          {/* Archived Skills */}
          {snapshot?.archived_skills && snapshot.archived_skills.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-slate-50/60 p-4 shadow-sm">
              <h4 className="text-xs font-bold text-slate-700 mb-2">
                🗄️ สกิลที่ถูกจัดเก็บชั่วคราว (.archive)
              </h4>
              <div className="space-y-1.5">
                {snapshot.archived_skills.map((skill) => (
                  <div
                    key={skill.name}
                    className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-2.5 py-2 text-xs"
                  >
                    <span className="truncate font-medium text-slate-700">{skill.name}</span>
                    {onQuickCommand && (
                      <button
                        type="button"
                        onClick={() => {
                          onQuickCommand(`/restore ${skill.name}`)
                          onClose()
                        }}
                        className="shrink-0 rounded-lg border border-sky-200 bg-sky-50 px-2 py-0.5 text-[11px] font-medium text-sky-700 hover:bg-sky-100"
                      >
                        ♻️ กู้คืน
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Self-Evolution Timeline */}
          {snapshot?.recent_audit_entries && snapshot.recent_audit_entries.length > 0 && (
            <div className="rounded-2xl border border-sky-100 bg-surface p-4 shadow-sm">
              <h4 className="text-xs font-bold text-sky-900 mb-2">📈 บันทึกวิวัฒนาการล่าสุด (Evolution Timeline)</h4>
              <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1 custom-scrollbar">
                {snapshot.recent_audit_entries.slice(0, 12).map((entry, idx) => (
                  <div
                    key={`${entry.ts}-${idx}`}
                    className="rounded-lg border border-sky-100/80 bg-white px-2.5 py-1.5 text-[11px]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="rounded bg-sky-50 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-800">
                        {entry.event}
                      </span>
                      <span className="text-[10px] text-slate-400">
                        {entry.ts ? entry.ts.slice(0, 19).replace('T', ' ') : ''}
                      </span>
                    </div>
                    <p className="mt-1 text-slate-600 line-clamp-2">{entry.summary}</p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="pt-4 border-t border-sky-100 text-center">
          <p className="text-[11px] text-slate-500">
            ระบบทำงานภายใต้การคุ้มกันของ AST Whitelist Guard และ Atomic File Locks
          </p>
        </div>
    </InPlaceDialog>
  )
}
