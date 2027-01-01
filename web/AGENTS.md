# Frontend Web Guidelines (`web/`)

This directory contains the React 19 + TypeScript + Vite frontend.

---

## 1. 💻 Coding & Component Standards

1. **Framework:** React 19, TypeScript (strict mode), Vite.
2. **Design System:** Use the Flow Sky design tokens defined in `src/index.css` (bright sky-glass financial cockpit palette, rounded cards, tabular numerals, clean typography, and accessible responsive layouts).
3. **API & SSE Contracts:** Generated TypeScript types reside in `src/api/types.generated.ts` (synced from FastAPI OpenAPI). Centralize all `fetch` calls and `EventSource` SSE streams inside `src/api/`: one module per subject, each put into `api` by `src/api/client.ts`, the only one pages import from (never construct raw `new EventSource(...)` inside components).
4. **State Management & Hook Safety:** Follow React Rules of Hooks strictly (declare all hooks unconditionally before any early `return`). Use custom React hooks (e.g. `useInvestorPrinciples`, `usePortfolioState`) with proper dependency arrays and error handling.

---

## 2. 🧪 Quality Gates & Verification

Before concluding frontend tasks, execute:
- OpenAPI type drift check: `npm --prefix web run check:types`
- Linter (`oxlint`): `npm --prefix web run lint`
- Type check: `npm --prefix web run typecheck`
- Test suite: `npm --prefix web test -- --run`
