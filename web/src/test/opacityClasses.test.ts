import { expect, it } from 'vitest'

const sources = import.meta.glob<string>('../**/*.{ts,tsx}', { query: '?raw', import: 'default', eager: true })

// Tailwind generates opacity in steps of 5 and silently drops anything else, e.g. bg-white/98
it('uses only opacity steps that Tailwind generates', () => {
  const invalid = Object.entries(sources).flatMap(([file, text]) =>
    file.endsWith('.test.ts') || file.endsWith('.test.tsx')
      ? []
      : [...text.matchAll(/\b(?:bg|text|border|ring|from|via|to|shadow|divide|fill|stroke)-[a-z][a-z0-9-]*\/(\d+)\b/g)]
          .filter(([, step]) => Number(step) % 5 !== 0)
          .map(([name]) => `${file}: ${name}`),
  )
  expect(Object.keys(sources).length).toBeGreaterThan(100)
  expect(invalid).toEqual([])
})
