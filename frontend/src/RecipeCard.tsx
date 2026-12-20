import type { Run } from './api'

export default function RecipeCard({ run }: { run: Run }) {
  const recipe = run.answer?.recipe
  const failed = run.validation?.checks.filter((check) => !check.passed) ?? []
  if (!recipe) {
    return <p className="problem" role="alert">The model’s reply could not be read as a recipe. The Answer tab shows it.</p>
  }
  const sources = run.prompt?.sources.filter((source) => recipe.source_ids.includes(source.id)) ?? []
  return (
    <div className="card">
      <h3>{recipe.title}</h3>
      <p className="meta">
        {run.answer!.label && <span className={`label ${run.answer!.label}`}>{run.answer!.label}</span>}
        {recipe.servings && <span>Serves {recipe.servings}</span>}
      </p>
      {run.validation?.notices.map((notice) => <p key={notice} className="notice">{notice}</p>)}
      {failed.length > 0 && (
        <div className="problem">
          <p>This recipe failed {failed.length} of {run.validation!.checks.length} checks:</p>
          <ul>{failed.map((check) => <li key={check.name}>{check.message}</li>)}</ul>
        </div>
      )}
      <h4>Ingredients</h4>
      <ul>
        {recipe.ingredients.map((line, index) => (
          <li key={index}>
            {[line.quantity, line.unit, line.name].filter(Boolean).join(' ')}
            {line.optional && ' (optional)'}
          </li>
        ))}
      </ul>
      {recipe.missing_ingredients.length > 0 && (
        <>
          <h4>You are missing</h4>
          <ul>{recipe.missing_ingredients.map((name) => <li key={name}>{name}</li>)}</ul>
        </>
      )}
      {recipe.substitutions.length > 0 && (
        <>
          <h4>Swaps</h4>
          <ul>
            {recipe.substitutions.map((swap, index) => (
              <li key={index}>{swap.with} instead of {swap.replace}{swap.source && ` (${swap.source})`}</li>
            ))}
          </ul>
        </>
      )}
      <h4>Steps</h4>
      <ol>{recipe.steps.map((step, index) => <li key={index}>{step}</li>)}</ol>
      {recipe.adaptation_notes && <><h4>Notes</h4><p>{recipe.adaptation_notes}</p></>}
      <h4>Sources</h4>
      {sources.length > 0
        ? <ul>{sources.map((source) => <li key={source.id}>{source.id}: {source.title}</li>)}</ul>
        : <p>None. The model wrote this from memory.</p>}
    </div>
  )
}
