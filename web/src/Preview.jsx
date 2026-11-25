import { useEffect, useRef } from 'react'

// Montre l'image 28x28 que le reseau recoit vraiment (utile pour comprendre ses erreurs)
export default function Preview({ pixels }) {
  const ref = useRef(null)

  useEffect(() => {
    const ctx = ref.current.getContext('2d')
    const img = ctx.createImageData(28, 28)
    for (let i = 0; i < 784; i++) {
      const v = pixels ? pixels[i] * 255 : 0
      img.data.set([v, v, v, 255], i * 4)
    }
    ctx.putImageData(img, 0, 0)
  }, [pixels])

  return <canvas ref={ref} width={28} height={28} className="preview" />
}
