export interface ParsedEquityStock {
  ticker: string
  market: 'US' | 'TH'
}

export function parseEquityStock(prompt: string, title?: string): ParsedEquityStock {
  const text = `${title || ''} ${prompt || ''}`
  const matchWithMarket = text.match(/วิเคราะห์หุ้น\s*([A-Z0-9.\-_]+)\s*\((US|TH)\)/i)
  if (matchWithMarket && matchWithMarket[1] && matchWithMarket[2]) {
    return {
      ticker: matchWithMarket[1].toUpperCase(),
      market: matchWithMarket[2].toUpperCase() as 'US' | 'TH',
    }
  }

  const matchTicker = text.match(/วิเคราะห์หุ้น\s*([A-Z0-9.\-_]+)/i)
  if (matchTicker && matchTicker[1]) {
    const ticker = matchTicker[1].toUpperCase()
    const isTH = ticker.endsWith('.BK') || ticker.endsWith('.TH')
    return {
      ticker,
      market: isTH ? 'TH' : 'US',
    }
  }

  return { ticker: 'AAPL', market: 'US' }
}

export function updateEquityPromptAndTitle(
  originalPrompt: string,
  originalTitle: string,
  newTicker: string,
  newMarket: 'US' | 'TH'
): { title: string; prompt: string } {
  const cleanTicker = newTicker.trim().toUpperCase()

  let updatedTitle = originalTitle
  if (originalTitle && /วิเคราะห์หุ้น\s*[A-Z0-9.\-_]+/i.test(originalTitle)) {
    updatedTitle = originalTitle.replace(
      /วิเคราะห์หุ้น\s*[A-Z0-9.\-_]+(?:\s*\((?:US|TH)\))?/i,
      `วิเคราะห์หุ้น ${cleanTicker} (${newMarket})`
    )
  } else {
    updatedTitle = `วิเคราะห์หุ้น ${cleanTicker} (${newMarket})`
  }

  let updatedPrompt = originalPrompt
  if (originalPrompt && /วิเคราะห์หุ้น\s*[A-Z0-9.\-_]+/i.test(originalPrompt)) {
    updatedPrompt = originalPrompt.replace(
      /วิเคราะห์หุ้น\s*[A-Z0-9.\-_]+(?:\s*\((?:US|TH)\))?/i,
      `วิเคราะห์หุ้น ${cleanTicker} (${newMarket})`
    )
  } else {
    updatedPrompt = `วิเคราะห์หุ้น ${cleanTicker} (${newMarket}) และดึงข่าวล่าสุดพร้อมประเมิน Valuation`
  }

  return { title: updatedTitle, prompt: updatedPrompt }
}
