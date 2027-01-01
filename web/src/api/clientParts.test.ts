import { describe, expect, it } from 'vitest'
import { api } from './client'

const PARTS = import.meta.glob<Record<string, unknown>>(['./*.ts', '!./*.test.ts', '!./client.ts', '!./types*.ts', '!./request.ts'], { eager: true })
const SOURCES = import.meta.glob<string>(['../**/*.{ts,tsx}', '!./*.ts'], { eager: true, query: '?raw', import: 'default' })

describe('the parts of the API client', () => {
  it('reach the pages complete, with no name given twice', () => {
    const names = Object.values(PARTS).flatMap((part) =>
      Object.entries(part).filter(([name]) => name.endsWith('Api')).flatMap(([, methods]) => Object.keys(methods as object)))
    expect(names.length).toBeGreaterThan(200)
    expect([...names, 'prefetchEquityTicker'].sort()).toEqual(Object.keys(api).sort())
  })

  it('are used through the client only, so a stand-in for it counts everywhere', () => {
    const around = Object.entries(SOURCES)
      .filter(([, text]) => [...text.matchAll(/from '[^']*\/api\/([\w.]+)'/g)].some(([, file]) => !['client', 'types', 'types.generated'].includes(file ?? '')))
      .map(([file]) => file)
    expect(Object.keys(SOURCES).length).toBeGreaterThan(100)
    expect(around).toEqual([])
  })
})
