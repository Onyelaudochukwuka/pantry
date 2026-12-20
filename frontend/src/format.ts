type Maybe = number | null | undefined

export const count = (value: Maybe) => (value == null ? 'unknown' : value.toLocaleString('en'))
export const seconds = (ms: Maybe) => (ms == null ? 'unknown' : `${(ms / 1000).toFixed(1)} s`)
export const cost = (usd: Maybe) => (usd == null ? 'unknown' : `$${usd.toFixed(5)}`)
