// Panneau du mode defi : montre le chiffre a dessiner et le score.
export default function Challenge({ target, score, onSkip }) {
  return (
    <div className="challenge">
      <span>Dessine un</span>
      <strong className="target">{target}</strong>
      <span className="score">Score : {score}</span>
      <button className="secondary" onClick={onSkip}>Passer</button>
    </div>
  )
}
