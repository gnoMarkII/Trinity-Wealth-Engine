/** Characters that can be inside a ticker, so "A" is not found in "KT-ASIAG-A", nor "V" in "ADV". */
const NAME_CHAR = 'A-Za-z0-9&_-'

/** Whether `text` names `symbol` as a whole word, not as letters inside another word. */
export function mentionsSymbol(text: string, symbol: string): boolean {
  const name = symbol.trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return name !== '' && new RegExp(`(?<![${NAME_CHAR}]|[A-Za-z0-9]\\.)${name}(?![${NAME_CHAR}]|\\.[A-Za-z0-9])`).test(text)
}
