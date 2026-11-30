// Charge le modele ONNX et fait la prediction dans le navigateur.
import * as ort from 'onnxruntime-web'

let sessionPromise = null

// On ne charge le modele qu'une seule fois
function getSession() {
  if (!sessionPromise) sessionPromise = ort.InferenceSession.create('/model.onnx')
  return sessionPromise
}

// Transforme les 10 scores du reseau en probabilites (somme = 1)
function softmax(scores) {
  const max = Math.max(...scores)
  const exps = Array.from(scores, (s) => Math.exp(s - max))
  const sum = exps.reduce((a, b) => a + b, 0)
  return exps.map((e) => e / sum)
}

// pixels : Float32Array de 784 valeurs (0 a 1).
// Renvoie les 10 probabilites + les activations des couches (pour la Neural view).
export async function predict(pixels) {
  const session = await getSession()
  const input = new ort.Tensor('float32', pixels, [1, 1, 28, 28])
  const out = await session.run({ image: input })
  return {
    probs: softmax(out.scores.data),
    layers: {
      act1: out.act1.data, // 32 cartes de 13x13
      act2: out.act2.data, // 64 cartes de 5x5
      hidden: out.hidden.data, // 128 neurones
    },
  }
}
