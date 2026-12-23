/** Prefix for amounts in a company's reporting currency: `$`, `฿`, or the code itself, such as `TWD `. */
export function statementCurrencyPrefix(code: string): string {
  if (code === 'USD') return '$'
  if (code === 'THB') return '฿'
  return `${code} `
}
