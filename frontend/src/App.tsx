import { useEffect, useState } from 'react'
import { fromSaved, request, type PantryItem, type Run } from './api'
import Chat from './Chat'
import Compare from './Compare'
import Inspector from './Inspector'
import Pantry from './Pantry'

export default function App() {
  const [run, setRun] = useState<Run>()
  const [comparison, setComparison] = useState<Run[]>()
  const [pantry, setPantry] = useState<PantryItem[]>([])
  const [pantryOpen, setPantryOpen] = useState(false)
  const [problem, setProblem] = useState('')

  async function reloadPantry() {
    try {
      setPantry(await request<PantryItem[]>('GET', '/pantry'))
      setProblem('')
    } catch (error) {
      setProblem((error as Error).message)
    }
  }

  useEffect(() => void reloadPantry(), [])

  async function loadRun(id: string) {
    setRun(fromSaved(await request<Run>('GET', `/runs/${id}`)))
  }

  return (
    <>
      <header className="top">
        <h1>Pantry</h1>
        <button aria-expanded={pantryOpen} onClick={() => setPantryOpen(!pantryOpen)}>
          {pantryOpen ? 'Hide my pantry' : `My pantry (${pantry.length})`}
        </button>
      </header>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {comparison && (
        <Compare
          runs={comparison}
          onClose={() => setComparison(undefined)}
          onInspect={(chosen) => {
            setRun(chosen)
            setComparison(undefined)
          }}
        />
      )}
      {/* Hidden, not removed, so the conversation is still there after a comparison. */}
      <main className={pantryOpen ? 'with-pantry' : ''} hidden={!!comparison}>
        <Chat
          pantry={pantry}
          onRun={setRun}
          onCompare={setComparison}
          onPantryChange={reloadPantry}
        />
        <Inspector run={run} onLoad={loadRun} />
        {pantryOpen && <Pantry items={pantry} onChange={reloadPantry} />}
      </main>
    </>
  )
}
