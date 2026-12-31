type Parts<T> = T extends (infer Item)[] ? Parts<Item>[] : T extends object ? { [Name in keyof T]?: Parts<T[Name]> } : T

/** A test names only the figures it is about; a name that the API does not have fails the type check. */
export function parts<T>(value: Parts<T>): T {
  return value as T
}
