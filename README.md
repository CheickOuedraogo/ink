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

## Entraîner

```
cd training
python train.py                                  # MNIST, 12 epochs
python train.py --epochs 40 --dataset emnist     # plus de données (GPU conseillé)
```

Le modèle est écrit dans `web/public/model.onnx` (ou `--output chemin.onnx`).
