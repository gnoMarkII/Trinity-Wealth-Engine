export interface AgentRosterItem {
  label: string
  sublabel: string
  icon: string
  nodeKeys: string[]
}

// รายชื่อ 5 Specialist Agents ของ Trinity Swarm (ภายใต้การกำกับของ Hermes Manager)
// เชื่อมโยง nodeKeys ครบทุก specialist state (quant, narrative, synthesizer, allocator, archivist)
export const AGENT_ROSTER: AgentRosterItem[] = [
  {
    label: 'Macro Quant',
    sublabel: 'Observable Matrix',
    icon: '📊',
    nodeKeys: ['macro_quant', 'post_quant'],
  },
  {
    label: 'Macro Economist',
    sublabel: 'Global Macro & Policy',
    icon: '🌐',
    nodeKeys: ['macro_economist', 'post_economist'],
  },
  {
    label: 'Strategic Allocator',
    sublabel: 'Guardrails & Regime',
    icon: '⚖️',
    nodeKeys: ['strategic_allocator', 'post_macro_intel'],
  },
  {
    label: 'Equity Intel',
    sublabel: '3-Stage Stock Deep Dive',
    icon: '📈',
    nodeKeys: [
      'equity_quant',
      'equity_narrative',
      'equity_synthesizer',
      'post_equity_quant',
      'post_equity_narrative',
      'post_equity_intel',
    ],
  },
  {
    label: 'Archivist',
    sublabel: 'Obsidian Memory Vault',
    icon: '📚',
    nodeKeys: ['archivist', 'prepare_archivist', 'post_archivist'],
  },
]
