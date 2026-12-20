import { useEffect, useRef } from 'react'
import { MODES, type Run } from './api'
import RecipeCard from './RecipeCard'
import { cost, count, seconds } from './format'

type Props = { runs: Run[]; onClose: () => void; onInspect: (run: Run) => void }

export default function Compare({ runs, onClose, onInspect }: Props) {
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    heading.current?.focus()
  }, [])
  return (
    <section className="compare" aria-label="Comparison">
      <button onClick={onClose}>Back to the chat</button>
      <h2 ref={heading} tabIndex={-1}>Four setups, one question</h2>
      <p className="said">{runs[0].request}</p>
      <div className="columns">
        {runs.map((run) => {
          const checks = run.validation?.checks ?? []
          return (
            <article key={run.mode}>
              <h3>{MODES[run.mode]}</h3>
              <dl>
                <dt>Tokens in</dt><dd>{count(run.usage?.input_tokens)}</dd>
                <dt>Tokens out</dt><dd>{count(run.usage?.output_tokens)}</dd>
                <dt>Time</dt><dd>{seconds(run.latency_ms)}</dd>
                <dt>Cost</dt><dd>{cost(run.usage?.estimated_cost_usd)}</dd>
                <dt>Checks passed</dt>
                <dd>{checks.length ? `${checks.filter((check) => check.passed).length} of ${checks.length}` : 'none'}</dd>
              </dl>
              <button onClick={() => onInspect(run)}>Inspect run {run.id}</button>
              {run.error ? <p className="problem">{run.error}</p> : <RecipeCard run={run} />}
            </article>
          )
        })}
      </div>
    </section>
  )
}
