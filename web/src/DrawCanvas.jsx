import { useEffect, useRef } from 'react'
import { clearCanvas } from './canvas.js'

const SIZE = 280

// Zone de dessin. Le parent recoit le canvas via `canvasRef`.
// `onDraw` est appele a chaque trait (utile pour le mode live).
export default function DrawCanvas({ canvasRef, onDraw }) {
  const drawing = useRef(false)

  // Au demarrage : pinceau blanc + fond noir
  useEffect(() => {
    setupBrush(canvasRef.current)
    clearCanvas(canvasRef.current)
  }, [canvasRef])

  function pos(e) {
    const rect = canvasRef.current.getBoundingClientRect()
    const ratio = SIZE / rect.width // le canvas peut etre redimensionne en CSS
    return [(e.clientX - rect.left) * ratio, (e.clientY - rect.top) * ratio]
  }

  function start(e) {
    drawing.current = true
    canvasRef.current.setPointerCapture(e.pointerId)
    const ctx = canvasRef.current.getContext('2d')
    const [x, y] = pos(e)
    ctx.beginPath()
    ctx.moveTo(x, y)
    ctx.lineTo(x, y) // un simple clic fait un point
    ctx.stroke()
    onDraw?.()
  }

  function move(e) {
    if (!drawing.current) return
    const ctx = canvasRef.current.getContext('2d')
    const [x, y] = pos(e)
    ctx.lineTo(x, y)
    ctx.stroke()
    onDraw?.()
  }

  function stop() {
    drawing.current = false
  }

  return (
    <canvas
      ref={canvasRef}
      width={SIZE}
      height={SIZE}
      className="canvas"
      onPointerDown={start}
      onPointerMove={move}
      onPointerUp={stop}
      onPointerLeave={stop}
    />
  )
}

// Pinceau blanc epais aux bouts arrondis
function setupBrush(canvas) {
  const ctx = canvas.getContext('2d')
  ctx.strokeStyle = 'white'
  ctx.lineWidth = 22
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
}
