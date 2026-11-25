// Affiche une barre par chiffre (0 a 9). Le meilleur est mis en couleur.
export default function Probabilities({ probs }) {
  const best = probs ? probs.indexOf(Math.max(...probs)) : -1

  return (
    <ul className="probs">
      {Array.from({ length: 10 }, (_, digit) => {
        const p = probs ? probs[digit] : 0
        return (
          <li key={digit} className={digit === best ? 'best' : ''}>
            <span className="digit">{digit}</span>
            <div className="bar">
              <div className="fill" style={{ width: `${p * 100}%` }} />
            </div>
            <span className="percent">{(p * 100).toFixed(1)}%</span>
          </li>
        )
      })}
    </ul>
  )
}
