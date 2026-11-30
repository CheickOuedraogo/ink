import { useRef, useState } from 'react'
import DrawCanvas from './DrawCanvas.jsx'
import Probabilities from './Probabilities.jsx'
import Preview from './Preview.jsx'
import NeuralView from './NeuralView.jsx'
import { canvasToPixels, clearCanvas } from './canvas.js'
import { predict } from './model.js'

const LIVE_DELAY = 150 // ms d'arret avant de predire

export default function App() {
  const canvasRef = useRef(null)
  const timer = useRef(null) // minuteur de prediction
  const lastRun = useRef(0) // numero de la derniere prediction lancee
  const [probs, setProbs] = useState(null) // 10 probabilites, ou null
  const [layers, setLayers] = useState(null) // activations internes du reseau
  const [pixels, setPixels] = useState(null) // image 28x28 envoyee au reseau

  async function runPredict() {
    const input = canvasToPixels(canvasRef.current)
    if (!input) return // rien dessine
    const id = ++lastRun.current
    const { probs: result, layers: acts } = await predict(input)
    if (id !== lastRun.current) return // une prediction plus recente est partie
    setPixels(input)
    setProbs(result)
    setLayers(acts)
  }

  // Appele a chaque trait : on attend une courte pause avant de predire (toujours en direct)
  function onDraw() {
    clearTimeout(timer.current)
    timer.current = setTimeout(runPredict, LIVE_DELAY)
  }

  function onClear() {
    clearTimeout(timer.current)
    lastRun.current++ // annule une prediction en cours
    clearCanvas(canvasRef.current)
    setProbs(null)
    setLayers(null)
    setPixels(null)
  }

  const best = probs ? probs.indexOf(Math.max(...probs)) : null

  return (
    <main>
      <h1>Ink</h1>
      <p className="subtitle">Dessine un chiffre de 0 à 9</p>

      <DrawCanvas canvasRef={canvasRef} onDraw={onDraw} />

      <div className="buttons">
        <button className="secondary" onClick={onClear}>Effacer</button>
      </div>

      <Preview pixels={pixels} />
      <h2 className="result">{best === null ? '?' : best}</h2>
      <Probabilities probs={probs} />
      <NeuralView pixels={pixels} layers={layers} />
    </main>
  )
}
