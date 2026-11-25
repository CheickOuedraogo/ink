import { useRef, useState } from 'react'
import DrawCanvas from './DrawCanvas.jsx'
import Probabilities from './Probabilities.jsx'
import Preview from './Preview.jsx'
import Challenge from './Challenge.jsx'
import { canvasToPixels, clearCanvas } from './canvas.js'
import { predict } from './model.js'

const LIVE_DELAY = 150 // ms d'arret avant de predire en mode live
const WIN_CONFIDENCE = 0.6 // le reseau doit etre sur a 60% pour valider le defi

const randomDigit = () => Math.floor(Math.random() * 10)

export default function App() {
  const canvasRef = useRef(null)
  const timer = useRef(null) // minuteur du mode live
  const lastRun = useRef(0) // numero de la derniere prediction lancee
  const [live, setLive] = useState(true)
  const [probs, setProbs] = useState(null) // 10 probabilites, ou null
  const [pixels, setPixels] = useState(null) // image 28x28 envoyee au reseau
  const [target, setTarget] = useState(null) // chiffre a dessiner (null = defi coupe)
  const [score, setScore] = useState(0)

  async function runPredict() {
    const input = canvasToPixels(canvasRef.current)
    if (!input) return // rien dessine
    const id = ++lastRun.current
    const result = await predict(input)
    if (id !== lastRun.current) return // une prediction plus recente est partie
    setPixels(input)
    setProbs(result)

    // Defi gagne : le reseau voit le bon chiffre avec assez de confiance
    const top = result.indexOf(Math.max(...result))
    if (target !== null && top === target && result[top] >= WIN_CONFIDENCE) {
      setScore((s) => s + 1)
      nextTarget()
    }
  }

  // Nouveau chiffre a dessiner, sur un canvas propre
  function nextTarget() {
    onClear()
    setTarget(randomDigit())
  }

  function toggleChallenge(on) {
    setScore(0)
    onClear()
    setTarget(on ? randomDigit() : null)
  }

  // Appele a chaque trait : on attend une courte pause avant de predire
  function onDraw() {
    if (!live && target === null) return // le defi predit toujours en direct
    clearTimeout(timer.current)
    timer.current = setTimeout(runPredict, LIVE_DELAY)
  }

  function onClear() {
    clearTimeout(timer.current)
    lastRun.current++ // annule une prediction en cours
    clearCanvas(canvasRef.current)
    setProbs(null)
    setPixels(null)
  }

  const best = probs ? probs.indexOf(Math.max(...probs)) : null

  return (
    <main>
      <h1>Ink</h1>
      <p className="subtitle">Dessine un chiffre de 0 à 9</p>

      <DrawCanvas canvasRef={canvasRef} onDraw={onDraw} />

      <div className="buttons">
        <button onClick={runPredict}>Predict</button>
        <button className="secondary" onClick={onClear}>Effacer</button>
      </div>

      <label className="live">
        <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} />
        Mode live
      </label>
      <label className="live">
        <input type="checkbox" checked={target !== null} onChange={(e) => toggleChallenge(e.target.checked)} />
        Mode défi
      </label>

      {target !== null && <Challenge target={target} score={score} onSkip={nextTarget} />}

      <Preview pixels={pixels} />
      <h2 className="result">{best === null ? '?' : best}</h2>
      <Probabilities probs={probs} />
    </main>
  )
}
