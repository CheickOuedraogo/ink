import { useRef, useState } from 'react'
import DrawCanvas from './DrawCanvas.jsx'
import Probabilities from './Probabilities.jsx'
import { canvasToPixels, clearCanvas } from './canvas.js'
import { predict } from './model.js'

export default function App() {
  const canvasRef = useRef(null)
  const [probs, setProbs] = useState(null) // 10 probabilites, ou null

  async function onPredict() {
    const pixels = canvasToPixels(canvasRef.current)
    if (!pixels) return // rien dessine
    setProbs(await predict(pixels))
  }

  function onClear() {
    clearCanvas(canvasRef.current)
    setProbs(null)
  }

  const best = probs ? probs.indexOf(Math.max(...probs)) : null

  return (
    <main>
      <h1>Ink</h1>
      <p className="subtitle">Dessine un chiffre de 0 à 9</p>

      <DrawCanvas canvasRef={canvasRef} />

      <div className="buttons">
        <button onClick={onPredict}>Predict</button>
        <button className="secondary" onClick={onClear}>Effacer</button>
      </div>

      <h2 className="result">{best === null ? '?' : best}</h2>
      <Probabilities probs={probs} />
    </main>
  )
}
