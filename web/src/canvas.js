// Outils pour le canvas de dessin (280x280).

// Efface tout (fond noir)
export function clearCanvas(canvas) {
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = 'black'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
}

// Transforme le dessin en image 28x28 comme MNIST :
// le chiffre est recadre, mis a 20x20 max, puis centre dans 28x28.
const SIZE = 28
const DIGIT_SIZE = 20

// Renvoie un Float32Array de 784 valeurs, ou null si le canvas est vide
export function canvasToPixels(canvas) {
  const ctx = canvas.getContext('2d')
  const { width, height } = canvas
  const data = ctx.getImageData(0, 0, width, height).data

  // 1. Cherche le rectangle qui contient le dessin
  let minX = width, minY = height, maxX = -1, maxY = -1
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[(y * width + x) * 4] > 20) {
        minX = Math.min(minX, x)
        maxX = Math.max(maxX, x)
        minY = Math.min(minY, y)
        maxY = Math.max(maxY, y)
      }
    }
  }
  if (maxX < 0) return null

  // 2. Reduit ce rectangle pour qu'il tienne dans 20x20 (sans le deformer)
  const w = maxX - minX + 1
  const h = maxY - minY + 1
  const scale = DIGIT_SIZE / Math.max(w, h)
  const small = document.createElement('canvas')
  small.width = small.height = SIZE
  const sctx = small.getContext('2d')
  sctx.fillStyle = 'black'
  sctx.fillRect(0, 0, SIZE, SIZE)
  sctx.imageSmoothingQuality = 'high'
  const dw = w * scale
  const dh = h * scale
  sctx.drawImage(canvas, minX, minY, w, h, (SIZE - dw) / 2, (SIZE - dh) / 2, dw, dh)

  // 3. Garde un seul canal (le rouge) et ramene entre 0 et 1
  const pixels = new Float32Array(SIZE * SIZE)
  const smallData = sctx.getImageData(0, 0, SIZE, SIZE).data
  for (let i = 0; i < pixels.length; i++) pixels[i] = smallData[i * 4] / 255
  return pixels
}
