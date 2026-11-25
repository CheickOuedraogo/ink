// Outils pour le canvas de dessin (280x280).

const SIZE = 28 // taille de l'image attendue par le modele
const DIGIT_SIZE = 20 // MNIST : le chiffre tient dans 20x20, centre dans 28x28

// Efface tout (fond noir)
export function clearCanvas(canvas) {
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = 'black'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
}

// Transforme le dessin en image 28x28 comme MNIST.
// Renvoie un Float32Array de 784 valeurs (0 a 1), ou null si le canvas est vide.
export function canvasToPixels(canvas) {
  const { width, height } = canvas
  const rgba = canvas.getContext('2d').getImageData(0, 0, width, height).data

  // Niveaux de gris (0 a 1) : on garde juste le canal rouge
  const gray = new Float32Array(width * height)
  for (let i = 0; i < gray.length; i++) gray[i] = rgba[i * 4] / 255

  const box = boundingBox(gray, width, height)
  if (!box) return null

  const digit = resize(gray, width, box) // chiffre mis a 20x20 max
  return centerOfMass(digit)
}

// Rectangle qui contient le dessin, ou null si tout est noir
function boundingBox(gray, width, height) {
  let minX = width, minY = height, maxX = -1, maxY = -1
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (gray[y * width + x] > 0.08) {
        minX = Math.min(minX, x)
        maxX = Math.max(maxX, x)
        minY = Math.min(minY, y)
        maxY = Math.max(maxY, y)
      }
    }
  }
  if (maxX < 0) return null
  return { x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 }
}

// Reduit le rectangle pour qu'il tienne dans 20x20 sans deformer le chiffre.
// Chaque petit pixel = moyenne des pixels du grand dessin qu'il recouvre
// (plus fiable que drawImage, qui peut "sauter" des pixels et casser le trait).
// Renvoie un tableau 28x28 (chiffre au milieu du rectangle).
function resize(gray, width, box) {
  const scale = DIGIT_SIZE / Math.max(box.w, box.h)
  const newW = Math.max(1, Math.round(box.w * scale))
  const newH = Math.max(1, Math.round(box.h * scale))
  const offX = Math.floor((SIZE - newW) / 2)
  const offY = Math.floor((SIZE - newH) / 2)
  const out = new Float32Array(SIZE * SIZE)

  for (let ty = 0; ty < newH; ty++) {
    for (let tx = 0; tx < newW; tx++) {
      // zone du grand dessin couverte par ce petit pixel
      const x0 = box.x + Math.floor((tx * box.w) / newW)
      const x1 = box.x + Math.max(x0 - box.x + 1, Math.ceil(((tx + 1) * box.w) / newW))
      const y0 = box.y + Math.floor((ty * box.h) / newH)
      const y1 = box.y + Math.max(y0 - box.y + 1, Math.ceil(((ty + 1) * box.h) / newH))
      let sum = 0
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) sum += gray[y * width + x]
      }
      out[(offY + ty) * SIZE + offX + tx] = sum / ((x1 - x0) * (y1 - y0))
    }
  }
  return out
}

// MNIST centre les chiffres par leur "centre de gravite" (pas par leur rectangle).
// On decale l'image pour que ce centre soit au milieu (14, 14).
function centerOfMass(img) {
  let total = 0, cx = 0, cy = 0
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const v = img[y * SIZE + x]
      total += v
      cx += v * x
      cy += v * y
    }
  }
  const shiftX = Math.round(SIZE / 2 - cx / total)
  const shiftY = Math.round(SIZE / 2 - cy / total)

  const out = new Float32Array(SIZE * SIZE)
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const nx = x + shiftX
      const ny = y + shiftY
      if (nx >= 0 && nx < SIZE && ny >= 0 && ny < SIZE) out[ny * SIZE + nx] = img[y * SIZE + x]
    }
  }
  return out
}
