# Ink — Devine ce que je dessine

Dessine un chiffre (0-9), un réseau de neurones le reconnaît directement dans ton navigateur.

## Structure

```
ink/
├── training/   # Python + PyTorch : entraîne le modèle, exporte en ONNX
└── web/        # React + ONNX Runtime Web : le site
```

## Flux

PyTorch (MNIST) → export ONNX → `web/public/model.onnx` → inférence dans le navigateur.
