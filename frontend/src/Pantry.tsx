import { useState, type FormEvent } from 'react'
import { request, type PantryItem } from './api'

export default function Pantry({ items, onChange }: { items: PantryItem[]; onChange: () => Promise<void> }) {
  const [name, setName] = useState('')
  const [problem, setProblem] = useState('')

  async function change(action: () => Promise<unknown>) {
    setProblem('')
    try {
      await action()
    } catch (error) {
      setProblem((error as Error).message)
      return false
    }
    await onChange()
    return true
  }

  async function add(event: FormEvent) {
    event.preventDefault()
    if (await change(() => request('PUT', '/pantry', { name, status: 'have' }))) setName('')
  }

  return (
    <aside aria-label="My pantry">
      <h2>My pantry</h2>
      <form onSubmit={add} className="inline">
        <label htmlFor="ingredient">Add an ingredient</label>
        <input id="ingredient" value={name} maxLength={100} onChange={(event) => setName(event.target.value)} />
        <button disabled={!name.trim()}>Add</button>
      </form>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {items.length === 0 && <p>Nothing saved yet. Pantry uses this list when a message names no ingredients.</p>}
      <ul className="pantry">
        {items.map((item) => (
          <li key={item.id}>
            <span>{item.name}</span>
            <select
              aria-label={`Status of ${item.name}`}
              value={item.status}
              onChange={(event) =>
                change(() => request('PUT', '/pantry', { name: item.name, status: event.target.value }))
              }
            >
              <option value="have">have</option>
              <option value="dont_have">don’t have</option>
            </select>
            <button
              className="quiet"
              aria-label={`Remove ${item.name}`}
              onClick={() => change(() => request('DELETE', `/pantry/${item.id}`))}
            >
              Remove
            </button>
          </li>
        ))}
      </ul>
    </aside>
  )
}
