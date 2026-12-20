import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ask, fromSaved, MODES, request, type Mode, type PantryItem, type Run } from './api'
import RecipeCard from './RecipeCard'

const DEMO =
  'I have chicken, ripe plantains, sesame seeds and spring onions. I want something protein-heavy and appetising. I don’t have honey, potatoes or mushrooms.'

const WORKING: Record<string, string> = {
  '': 'Reading your pantry…',
  pantry: 'Reading your message…',
  intent: 'Searching for recipes…',
  search: 'Ranking the recipes…',
  rank: 'Preparing the sources…',
  prompt: 'Waiting for the model…',
  writing: 'Writing the recipe…',
  generate: 'Checking the recipe…',
  validate: 'Fixing what the checks found…',
}

type Props = {
  pantry: PantryItem[]
  onRun: (run: Run) => void
  onCompare: (runs: Run[]) => void
  onPantryChange: () => Promise<void>
}

export default function Chat({ pantry, onRun, onCompare, onPantryChange }: Props) {
  const [runs, setRuns] = useState<Run[]>([])
  const [message, setMessage] = useState('')
  const [mode, setMode] = useState<Mode>('advanced_rag')
  const [fresh, setFresh] = useState(false)
  const [busy, setBusy] = useState<'ask' | 'compare'>()
  const [problem, setProblem] = useState('')
  const latest = useRef<HTMLElement>(null)

  const last = runs.at(-1)
  const previous = !fresh && last?.answer?.recipe ? last : undefined

  useEffect(() => {
    // Braces matter: newer browsers return a promise here, and an effect must not.
    latest.current?.scrollIntoView({ block: 'start' })
  }, [runs.length, last?.answer])

  async function send(event: FormEvent) {
    event.preventDefault()
    const text = message.trim()
    if (!text || busy) return
    setBusy('ask')
    setProblem('')
    const start: Run = { mode, request: text, live: { writing: '', stage: '' } }
    const show = (run: Run) => {
      setRuns([...runs, run])
      onRun(run)
    }
    show(start)
    setMessage('')
    await ask(start, previous?.id, show)
    setFresh(false)
    setBusy(undefined)
  }

  async function compare() {
    setBusy('compare')
    setProblem('')
    try {
      onCompare((await request<Run[]>('POST', '/compare', { message: message.trim() })).map(fromSaved))
    } catch (error) {
      setProblem((error as Error).message)
    }
    setBusy(undefined)
  }

  return (
    <section className="chat" aria-label="Chat">
      <div className="conversation">
        {runs.length === 0 && (
          <div className="welcome">
            <h2>What do you have at home?</h2>
            <p>Say what you have, what you don’t have, and what you feel like eating.</p>
            <button onClick={() => setMessage(DEMO)}>Use the demo message</button>
          </div>
        )}
        {runs.map((run, index) => (
          <article key={index} ref={index === runs.length - 1 ? latest : undefined}>
            <p className="said">{run.request}</p>
            {run.live && <p role="status">{WORKING[run.live.stage]}</p>}
            {run.error && <p className="problem" role="alert">{run.error}</p>}
            {run.answer && !run.live && <RecipeCard run={run} />}
            {!run.live && <SaveOffer run={run} pantry={pantry} onSaved={onPantryChange} />}
            {run.id && index < runs.length - 1 && (
              <button className="quiet" onClick={() => onRun(run)}>Show this run in the Inspector</button>
            )}
          </article>
        ))}
      </div>

      <form onSubmit={send}>
        {previous && (
          <p className="following">
            This will be a follow-up to “{previous.answer!.recipe!.title}”.{' '}
            <button type="button" className="quiet" onClick={() => setFresh(true)}>
              Ask something new instead
            </button>
          </p>
        )}
        <label htmlFor="message">Message</label>
        <textarea
          id="message"
          rows={3}
          maxLength={2000}
          value={message}
          onChange={(event) => setMessage(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              event.currentTarget.form!.requestSubmit()
            }
          }}
        />
        {problem && <p className="problem" role="alert">{problem}</p>}
        <div className="actions">
          <label>
            Setup{' '}
            <select value={mode} onChange={(event) => setMode(event.target.value as Mode)}>
              {Object.entries(MODES).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </label>
          <button type="button" disabled={!message.trim() || !!busy} onClick={compare}>
            {busy === 'compare' ? 'Comparing…' : 'Compare all four'}
          </button>
          <button className="primary" disabled={!message.trim() || !!busy}>
            {busy === 'ask' ? 'Cooking…' : 'Send'}
          </button>
        </div>
      </form>
    </section>
  )
}

function SaveOffer({ run, pantry, onSaved }: { run: Run; pantry: PantryItem[]; onSaved: () => Promise<void> }) {
  const [state, setState] = useState<'offer' | 'saved' | 'dismissed'>('offer')
  const [problem, setProblem] = useState('')
  const mentioned = run.filters?.mentioned
  if (!mentioned || state === 'dismissed') return null
  if (state === 'saved') return <p role="status">Saved to your pantry.</p>

  const items = [
    ...mentioned.available.map((name) => ({ name, status: 'have' as const })),
    ...mentioned.excluded.map((name) => ({ name, status: 'dont_have' as const })),
  ].filter(
    ({ name, status }) =>
      !run.filters!.unknown.includes(name) &&
      !pantry.some((item) => item.name === name && item.status === status),
  )
  if (items.length === 0) return null

  async function save() {
    try {
      for (const item of items) await request('PUT', '/pantry', item)
      setState('saved')
    } catch (error) {
      setProblem((error as Error).message)
    }
    await onSaved()
  }

  const list = (status: PantryItem['status']) =>
    items.filter((item) => item.status === status).map((item) => item.name).join(', ')
  return (
    <div className="offer">
      <p>
        Save to your pantry?
        {list('have') && <> Have: {list('have')}.</>}
        {list('dont_have') && <> Don’t have: {list('dont_have')}.</>}
      </p>
      {problem && <p className="problem" role="alert">{problem}</p>}
      <button onClick={save}>Save</button>{' '}
      <button className="quiet" onClick={() => setState('dismissed')}>Not now</button>
    </div>
  )
}
