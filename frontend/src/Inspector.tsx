import { useState, type FormEvent, type KeyboardEvent, type ReactNode } from 'react'
import { MODES, STAGES, type Check, type Query, type Run } from './api'
import { cost, count, seconds } from './format'
import { Similarity, EmbeddingMap, Tokens } from './Teaching'

const RUN_TABS: Record<string, (run: Run) => ReactNode> = {
  Intent,
  Search,
  Ranking,
  Prompt,
  Answer,
  Validation,
  Run: Totals,
}
const TEACHING_TABS: Record<string, () => ReactNode> = {
  Tokens: () => <Tokens />,
  Similarity: () => <Similarity />,
  Map: () => <EmbeddingMap />,
}
const TABS = [...Object.keys(RUN_TABS), ...Object.keys(TEACHING_TABS)]

export default function Inspector({ run, onLoad }: { run?: Run; onLoad: (id: string) => Promise<void> }) {
  const [tab, setTab] = useState('Intent')
  const [id, setId] = useState('')
  const [problem, setProblem] = useState('')

  async function load(event: FormEvent) {
    event.preventDefault()
    try {
      await onLoad(id)
      setProblem('')
    } catch (error) {
      setProblem((error as Error).message)
    }
  }

  function move(event: KeyboardEvent) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key]
    if (!step) return
    const next = TABS[(TABS.indexOf(tab) + step + TABS.length) % TABS.length]
    setTab(next)
    document.getElementById(`tab-${next}`)?.focus()
  }

  const showsRun = tab in RUN_TABS
  return (
    <section className="inspector" aria-label="Inspector">
      <div className="inspector-top">
        <h2>Inspector</h2>
        <form onSubmit={load} className="inline">
          <label htmlFor="run-id">Load run</label>
          <input id="run-id" type="number" min="1" required value={id} onChange={(event) => setId(event.target.value)} />
          <button>Load</button>
        </form>
      </div>
      {problem && <p className="problem" role="alert">{problem}</p>}
      <div role="tablist" aria-label="Stages" onKeyDown={move}>
        {TABS.map((name) => (
          <button
            key={name}
            id={`tab-${name}`}
            role="tab"
            aria-selected={tab === name}
            aria-controls="tab-panel"
            tabIndex={tab === name ? 0 : -1}
            onClick={() => setTab(name)}
          >
            {name}
          </button>
        ))}
      </div>
      <div id="tab-panel" role="tabpanel" aria-labelledby={`tab-${tab}`} tabIndex={0}>
        {showsRun && run && (
          <p className="meta">
            {run.id ? `Run ${run.id}` : 'Running now'} · {MODES[run.mode]}
          </p>
        )}
        {showsRun && run?.error && <p className="problem">Stopped: {run.error}</p>}
        {!showsRun && TEACHING_TABS[tab]()}
        {showsRun && (run ? RUN_TABS[tab](run) : <p>Send a message, or load a saved run, to see each stage here.</p>)}
      </div>
    </section>
  )
}

const Empty = ({ run, skippable = false }: { run: Run; skippable?: boolean }) => (
  <p>
    {run.live
      ? 'This stage has not finished yet.'
      : skippable && run.mode !== 'advanced_rag' && !run.error
        ? 'This setup skips this stage.'
        : 'There is nothing saved for this stage.'}
  </p>
)

const list = (names: (string | number)[]) => names.join(', ') || 'none'

function Intent(run: Run) {
  const intent = run.filters
  return (
    <>
      {intent ? (
        <>
          {intent.problem && <p className="notice">{intent.problem}</p>}
          <dl>
            <dt>Has</dt><dd>{list(intent.available)}</dd>
            <dt>Does not have or want</dt><dd>{list(intent.excluded)}</dd>
            <dt>Wants</dt><dd>{intent.desired}</dd>
            <dt>Dietary rules</dt><dd>{list(intent.dietary)}</dd>
            <dt>Time limit</dt><dd>{intent.time_limit_minutes ? `${intent.time_limit_minutes} minutes` : 'none'}</dd>
            <dt>Servings</dt><dd>{intent.servings ?? 'not stated'}</dd>
            <dt>Unknown names</dt><dd>{list(intent.unknown)}</dd>
            <dt>Read by</dt><dd>{intent.read_by === 'model' ? 'the model' : 'code, without the model'}</dd>
          </dl>
        </>
      ) : <Empty run={run} />}
      <h3>Saved pantry at the time</h3>
      <p>
        {list((run.pantry_snapshot ?? []).map((item) => (item.status === 'have' ? item.name : `${item.name} (don’t have)`)))}
      </p>
    </>
  )
}

function Search(run: Run) {
  const found = run.candidates
  if (!found) return <Empty run={run} skippable />
  const titles = new Map(run.ranks?.map((item) => [item.recipe_id, item.title]))
  return (
    <>
      <SearchQuery name="By meaning" query={found.semantic} score="similarity" titles={titles} />
      <SearchQuery name="By keyword" query={found.lexical} score="rank" titles={titles} />
      <SearchQuery name="Ingredient coverage" query={found.coverage} titles={titles} />
      {found.guides.length > 0 && (
        <>
          <h3>Guides for what is missing</h3>
          <ul>
            {found.guides.map((guide) => (
              <li key={guide.id}>
                {guide.section} <span className="meta">({guide.similarity.toFixed(3)}, for {guide.searched_for})</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </>
  )
}

type QueryProps = { name: string; query: Query | null; score?: string; titles: Map<number, string> }

function SearchQuery({ name, query, score, titles }: QueryProps) {
  return (
    <>
      <h3>{name}</h3>
      {!query ? <p>Not run for this question.</p> : (
        <>
          <details>
            <summary>SQL and parameters</summary>
            <pre>{query.sql}</pre>
            <dl>
              {Object.entries(query.params).map(([key, value]) => (
                <div key={key}><dt>:{key}</dt><dd>{parameter(value)}</dd></div>
              ))}
            </dl>
          </details>
          {query.rows.length === 0 && <p>No results.</p>}
          <ol>
            {query.rows.map((row, index) => (
              <li key={index}>
                {titles.get((row.recipe_id ?? row.id) as number) ?? String(row.text ?? '').split('\n')[0]}{' '}
                <span className="meta">
                  {score ? (row[score] as number).toFixed(3) : `${row.have} of ${row.required}`}
                </span>
              </li>
            ))}
          </ol>
        </>
      )}
    </>
  )
}

function parameter(value: unknown) {
  if (!Array.isArray(value)) return String(value)
  if (value.length < 50) return list(value)
  return `${value.slice(0, 4).map((number) => number.toFixed(4)).join(', ')}… (${value.length} numbers)`
}

function Ranking(run: Run) {
  if (!run.ranks) return <Empty run={run} skippable />
  return (
    <ol className="ranks">
      {run.ranks.map((item) => (
        <li key={item.recipe_id}>
          <strong>{item.title}</strong> <span className={`label ${item.label}`}>{item.label}</span>
          <p>
            Score {item.score.toFixed(3)}: relevance {item.relevance.toFixed(2)}, coverage {item.have} of{' '}
            {item.required}, preference {item.preference_fit.toFixed(0)}
          </p>
          {item.missing.length > 0 && <p>Missing: {list(item.missing)}</p>}
        </li>
      ))}
    </ol>
  )
}

function Prompt(run: Run) {
  if (!run.prompt) return <Empty run={run} />
  return (
    <>
      <p>About {count(run.prompt.estimated_tokens)} tokens, counted with the embedding model’s tokenizer.</p>
      <h3>Sources</h3>
      {run.prompt.sources.length === 0 && <p>None.</p>}
      <ul>{run.prompt.sources.map((source) => <li key={source.id}>{source.id}: {source.title} ({source.kind.replace('_', ' ')})</li>)}</ul>
      {run.prompt.messages.map((message, index) => (
        <div key={index}>
          <h3>{message.role === 'system' ? 'System message' : 'User message'}</h3>
          <pre>{message.content}</pre>
        </div>
      ))}
    </>
  )
}

function Answer(run: Run) {
  if (run.live?.writing) return <><h3>Raw reply</h3><pre>{run.live.writing}</pre></>
  if (!run.answer) return <Empty run={run} />
  return (
    <>
      {run.answer.attempts.map((raw, index) => (
        <div key={index}>
          <h3>{index === 0 ? 'Raw reply' : 'Raw reply after the repair'}</h3>
          <pre>{raw || '(empty)'}</pre>
        </div>
      ))}
      <h3>Parsed recipe</h3>
      {run.answer.recipe ? <pre>{JSON.stringify(run.answer.recipe, null, 2)}</pre> : <p>The reply could not be read.</p>}
    </>
  )
}

function Validation(run: Run) {
  if (!run.validation) return <Empty run={run} />
  const { attempts, notices } = run.validation
  return (
    <>
      {attempts.map((checks, index) => (
        <div key={index}>
          {attempts.length > 1 && <h3>{index === 0 ? 'First reply' : 'After the repair'}</h3>}
          <Checks checks={checks} />
        </div>
      ))}
      {notices.map((notice) => <p key={notice} className="notice">{notice}</p>)}
      <p className="meta">These checks test that the recipe is consistent. They do not test food safety.</p>
    </>
  )
}

const Checks = ({ checks }: { checks: Check[] }) => (
  <ul className="checks">
    {checks.map((check) => (
      <li key={check.name}>
        <span className={`label ${check.passed ? 'exact' : 'failed'}`}>{check.passed ? 'pass' : 'fail'}</span> {check.message}
      </li>
    ))}
  </ul>
)

function Totals(run: Run) {
  const usage = run.usage
  if (!usage) return <Empty run={run} />
  return (
    <>
      <dl>
        <dt>Model</dt><dd>{usage.model || 'not set'}</dd>
        <dt>Tokens in</dt><dd>{count(usage.input_tokens)}</dd>
        <dt>Tokens out</dt><dd>{count(usage.output_tokens)}</dd>
        <dt>Estimated cost</dt><dd>{cost(usage.estimated_cost_usd)}</dd>
        <dt>Time to first token</dt><dd>{seconds(usage.time_to_first_token_ms)}</dd>
        <dt>Total time</dt><dd>{seconds(run.latency_ms)}</dd>
      </dl>
      <h3>Time per stage</h3>
      <dl>
        {STAGES.filter((stage) => stage in usage.stages_ms).map((stage) => (
          <div key={stage}><dt>{stage}</dt><dd>{count(usage.stages_ms[stage])} ms</dd></div>
        ))}
      </dl>
    </>
  )
}
