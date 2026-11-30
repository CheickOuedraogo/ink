import { useEffect, useRef } from 'react'

// Dessine `count` cartes de taille size x size dans une grille de `cols` colonnes.
// Chaque carte est normalisee sur la couche entiere : clair = neurone tres actif.
function drawMaps(canvas, data, count, size, cols) {
  const rows = Math.ceil(count / cols)
  const gap = 1
  const w = cols * (size + gap)
  const h = rows * (size + gap)
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  const img = ctx.createImageData(w, h)
  const max = data ? Math.max(...data, 1e-6) : 1
  for (let m = 0; m < count; m++) {
    const ox = (m % cols) * (size + gap)
    const oy = Math.floor(m / cols) * (size + gap)
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const v = data ? data[m * size * size + y * size + x] / max : 0
        const p = ((oy + y) * w + ox + x) * 4
        // violet (couleur d'accent) : du noir vers le clair
        img.data[p] = 20 + v * 180
        img.data[p + 1] = 20 + v * 130
        img.data[p + 2] = 30 + v * 225
        img.data[p + 3] = 255
      }
    }
  }
  ctx.putImageData(img, 0, 0)
}

function Maps({ data, count, size, cols, label, hint }) {
  const ref = useRef(null)
  useEffect(() => {
    drawMaps(ref.current, data, count, size, cols)
  }, [data, count, size, cols])
  return (
    <figure className="nv-layer">
      <figcaption>
        {label} <span>{hint}</span>
      </figcaption>
      <canvas ref={ref} className="nv-maps" />
    </figure>
  )
}

// Montre ce qui se passe dans le reseau apres le dessin, couche par couche.
export default function NeuralView({ pixels, layers }) {
  if (!pixels || !layers) return null
  return (
    <section className="neural">
      <h3>Neural view</h3>
      <p className="nv-intro">Clair = neurone très actif. Le réseau lit l'image de haut en bas.</p>
      <Maps data={layers.act1} count={32} size={13} cols={8} label="Couche 1" hint="32 détecteurs de traits (bords, courbes)" />
      <Maps data={layers.act2} count={64} size={5} cols={16} label="Couche 2" hint="64 détecteurs de formes" />
      <Maps data={layers.hidden} count={128} size={1} cols={32} label="Couche dense" hint="128 neurones qui votent" />
    </section>
  )
}
