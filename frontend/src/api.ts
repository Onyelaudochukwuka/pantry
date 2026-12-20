export const MODES = {
  advanced_rag: 'Full pipeline',
  vanilla_rag: 'Search by meaning only',
  full_context: 'Whole collection',
  no_context: 'No sources',
} as const
export type Mode = keyof typeof MODES

export type Row = Record<string, unknown>
export type Query = { sql: string; params: Record<string, unknown>; rows: Row[] }
export type Names = { available: string[]; excluded: string[] }
export type Intent = Names & {
  dietary: string[]
  desired: string
  time_limit_minutes: number | null
  servings: number | null
  unknown: string[]
  mentioned: Names
  read_by: 'model' | 'code'
  problem: string | null
}
export type Ranked = {
  recipe_id: number
  title: string
  relevance: number
  coverage: number
  preference_fit: number
  score: number
  label: 'exact' | 'adapted'
  have: number
  required: number
  missing: string[]
}
export type Source = { id: string; kind: string; title: string; text: string }
export type Recipe = {
  title: string
  servings: number | null
  based_on: string | null
  ingredients: { name: string; quantity: number | null; unit: string | null; optional: boolean }[]
  missing_ingredients: string[]
  substitutions: { replace: string; with: string; source: string | null }[]
  steps: string[]
  source_ids: string[]
  adaptation_notes: string | null
}
export type Check = { name: string; passed: boolean; message: string }
export type Guide = { id: number; section: string | null; text: string; similarity: number; searched_for: string }
export type Candidates = {
  semantic: Query | null
  lexical: Query | null
  coverage: Query | null
  guides: Guide[]
}
export type Usage = {
  model: string
  calls: { stage: string; input_tokens: number | null; output_tokens: number | null; ms: number }[]
  input_tokens: number | null
  output_tokens: number | null
  estimated_cost_usd: number | null
  time_to_first_token_ms: number | null
  stages_ms: Record<string, number>
  error?: string
  stage?: string
}

/** A question and everything it produced. A live run fills in as events arrive. */
export type Run = {
  id?: number
  mode: Mode
  request: string
  pantry_snapshot?: { name: string; status: string }[] | null
  filters?: Intent | null
  candidates?: Candidates | null
  ranks?: Ranked[] | null
  prompt?: { messages: { role: string; content: string }[]; sources: Source[]; estimated_tokens: number } | null
  answer?: { raw: string; recipe: Recipe | null; label: string | null; attempts: string[] } | null
  validation?: { passed: boolean; checks: Check[]; attempts: Check[][]; notices: string[] } | null
  usage?: Usage | null
  latency_ms?: number | null
  /** Only while it runs. */
  live?: { writing: string; stage: string }
  error?: string
}

export type PantryItem = { id: number; name: string; status: 'have' | 'dont_have' }

export async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new Error('Cannot reach the backend. Check the terminal running make dev.')
  }
  if (!response.ok) throw new Error(await problem(response))
  return response.status === 204 ? (undefined as T) : response.json()
}

async function problem(response: Response): Promise<string> {
  const body = await response.json().catch(() => null)
  if (typeof body?.detail === 'string') return body.detail
  return response.status >= 500
    ? 'The backend had a problem. Check the terminal running make dev.'
    : 'The backend did not accept that.'
}

/** A run saved with an error keeps it in `usage`. */
export function fromSaved(run: Run): Run {
  return run.usage?.error ? { ...run, error: run.usage.error } : run
}

const COLUMNS: Record<string, keyof Run> = {
  pantry: 'pantry_snapshot',
  intent: 'filters',
  search: 'candidates',
  rank: 'ranks',
  prompt: 'prompt',
  generate: 'answer',
  validate: 'validation',
}

/** In the order they run. */
export const STAGES = Object.keys(COLUMNS)

function apply(run: Run, event: string, data: any): Run {
  const live = run.live ?? { writing: '', stage: '' }
  switch (event) {
    case 'token':
      // After a finished attempt, the next token starts the repair.
      return live.stage === 'writing'
        ? { ...run, live: { ...live, writing: live.writing + data.text } }
        : { ...run, live: { stage: 'writing', writing: data.text } }
    case 'stage': {
      const next = { ...run, [COLUMNS[data.stage]]: data.data, live: { ...live, stage: data.stage } }
      if (data.guides && next.candidates) next.candidates = { ...next.candidates, guides: data.guides }
      return next
    }
    case 'done':
      return { ...run, ...data, id: data.run_id, live: undefined }
    case 'error':
      return { ...run, id: data.run_id, error: data.message, live: undefined }
    default:
      return run
  }
}

export async function ask(start: Run, previousRunId: number | undefined, onChange: (run: Run) => void) {
  let run = start
  const fail = (message: string) => onChange({ ...run, error: message, live: undefined })
  try {
    const response = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: run.request, mode: run.mode, previous_run_id: previousRunId }),
    })
    if (!response.ok || !response.body) return fail(await problem(response))
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += value
      const blocks = buffer.split('\n\n')
      buffer = blocks.pop()!
      for (const block of blocks) {
        const [event, data] = block.split('\n')
        run = apply(run, event.slice('event: '.length), JSON.parse(data.slice('data: '.length)))
      }
      onChange(run)
    }
    if (run.live) fail('The connection closed before the recipe was finished.')
  } catch {
    fail('Lost the connection to the backend. Check the terminal running make dev.')
  }
}
