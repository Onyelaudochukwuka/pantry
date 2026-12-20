import { useEffect, useState, type FormEvent } from 'react'
import { request } from './api'

/** Runs a request and keeps its result or its error. */
function useRequest<T>() {
  const [result, setResult] = useState<T>()
  const [problem, setProblem] = useState('')
  async function run(method: string, path: string, body?: unknown) {
    try {
      setResult(await request<T>(method, path, body))
      setProblem('')
    } catch (error) {
      setProblem((error as Error).message)
    }
  }
  return { result, run, alert: problem && <p className="problem" role="alert">{problem}</p> }
}

export function Tokens() {
  const [text, setText] = useState('Ripe plantains and spring onions')
  const { result, run, alert } = useRequest<{ count: number; ids: number[]; tokens: string[] }>()
  const submit = (event: FormEvent) => {
    event.preventDefault()
    run('POST', '/tokenize', { text })
  }
  return (
    <>
      <p>The embedding model reads pieces of words, each with a number. It reads at most 512 at once.</p>
      <form onSubmit={submit}>
        <label htmlFor="tokenize">Text</label>
        <textarea id="tokenize" rows={2} maxLength={5000} value={text} onChange={(event) => setText(event.target.value)} />
        <button disabled={!text.trim()}>Split into tokens</button>
      </form>
      {alert}
      {result && (
        <>
          <h3>{result.count} tokens</h3>
          <ul className="tokens">
            {result.tokens.map((token, index) => <li key={index}>{token} <small>{result.ids[index]}</small></li>)}
          </ul>
        </>
      )}
    </>
  )
}

export function Similarity() {
  const [a, setA] = useState('honey')
  const [b, setB] = useState('maple syrup')
  const { result, run, alert } = useRequest<{ similarity: number }>()
  const submit = (event: FormEvent) => {
    event.preventDefault()
    run('POST', '/similarity', { a, b })
  }
  return (
    <>
      <p>How close two texts are in meaning. 1 is the same. This model rarely goes below 0.4, so compare pairs with each other.</p>
      <form onSubmit={submit}>
        <label htmlFor="text-a">First text</label>
        <input id="text-a" maxLength={5000} value={a} onChange={(event) => setA(event.target.value)} />
        <label htmlFor="text-b">Second text</label>
        <input id="text-b" maxLength={5000} value={b} onChange={(event) => setB(event.target.value)} />
        <button disabled={!a.trim() || !b.trim()}>Compare</button>
      </form>
      {alert}
      {result && <p className="big" role="status">{result.similarity.toFixed(3)}</p>}
    </>
  )
}

type Point = { chunk_id: number; title: string; section: string | null; kind: string; x: number; y: number }

export function EmbeddingMap() {
  const { result: points, run, alert } = useRequest<Point[]>()
  const [chosen, setChosen] = useState<Point>()
  useEffect(() => void run('GET', '/embeddings/projection'), [])
  if (!points) return alert || <p>Loading the map…</p>
  if (points.length === 0) return <p>There are no chunks yet. Run make seed.</p>

  const scale = (key: 'x' | 'y', size: number) => {
    const values = points.map((point) => point[key])
    const low = Math.min(...values)
    const span = Math.max(...values) - low || 1
    return (point: Point) => 12 + ((point[key] - low) / span) * (size - 24)
  }
  const x = scale('x', 600)
  const y = scale('y', 400)
  return (
    <>
      <p>Every chunk, placed so that similar meanings sit near each other. Two directions out of 384 are shown, so some neighbours are hidden.</p>
      <svg viewBox="0 0 600 400" role="img" aria-label={`Map of ${points.length} chunks. The list below names them.`}>
        {points.map((point) => {
          const shape = { className: `point ${point.kind}`, onMouseEnter: () => setChosen(point), onClick: () => setChosen(point) }
          return point.kind === 'recipe'
            ? <circle key={point.chunk_id} cx={x(point)} cy={y(point)} r="8" {...shape} />
            : <rect key={point.chunk_id} x={x(point) - 8} y={y(point) - 8} width="16" height="16" {...shape} />
        })}
      </svg>
      <p className="meta">Circles are recipes. Squares are guides. Point at one to see its name.</p>
      <p className="chosen">{chosen && `${chosen.title}${chosen.kind === 'recipe' ? '' : `: ${chosen.section}`}`}</p>
      <details>
        <summary>All {points.length} chunks</summary>
        <ul>{points.map((point) => <li key={point.chunk_id}>{point.title} ({point.x.toFixed(2)}, {point.y.toFixed(2)})</li>)}</ul>
      </details>
    </>
  )
}
