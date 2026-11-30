# Ink — Devine ce que je dessine

Dessine un chiffre (0-9), un réseau de neurones le reconnaît en direct dans ton navigateur, et la **Neural view** montre ce qui se passe à l'intérieur du réseau.

<p align="center">
  <img src="docs/demo.gif" alt="Démo : les chiffres 3, 7 et 2 dessinés puis reconnus en direct, avec la Neural view" width="320">
</p>

Aucun serveur : le modèle (~900 Ko) tourne côté client avec ONNX Runtime Web.

## Structure

```
ink/
├── training/   # Python + PyTorch : entraîne, exporte en ONNX, évalue
├── web/        # React + ONNX Runtime Web : le site
└── docs/       # démo et images de training/evaluate.py
```

## Lancer

```
cd web && npm install && npm run dev
```

## 1. Architecture du CNN

Petit CNN défini dans [training/train.py](training/train.py) (`Net`) : image 1×28×28 en entrée, 10 scores en sortie.

| Étape | Couche | Sortie |
|---|---|---|
| Bloc 1 | Conv 3×3 (32 filtres) → ReLU → MaxPool 2×2 | 32 × 13 × 13 |
| Bloc 2 | Conv 3×3 (64 filtres) → ReLU → MaxPool 2×2 | 64 × 5 × 5 |
| Dense | Flatten (1600) → Linear 128 → ReLU → Dropout 0.3 | 128 |
| Sortie | Linear 10 | 10 scores → softmax |

- Les convolutions détectent des motifs locaux (bords, courbes), puis des formes plus grandes.
- Le Dropout évite d'apprendre par cœur.
- Optimiseur Adam (lr 1e-3), perte CrossEntropy.

## 2. Dataset MNIST et prétraitement

**MNIST** : 60 000 images d'entraînement et 10 000 de test, chiffres blancs sur fond noir, 28×28 en niveaux de gris. (`--dataset emnist` permet d'entraîner sur 240 000 images.)

**À l'entraînement**, on déforme les images (rotation ±15°, décalage, zoom, inclinaison) et, une fois sur deux, on épaissit le trait. Le pinceau du site est plus gros et moins propre que les chiffres MNIST.

**Dans le navigateur** ([web/src/canvas.js](web/src/canvas.js)), le dessin 280×280 est transformé comme MNIST :
1. niveaux de gris entre 0 et 1 ;
2. rectangle englobant du tracé ;
3. réduction pour tenir dans 20×20, sans déformer, par moyenne des pixels ;
4. centrage de l'image 28×28 par centre de gravité (comme MNIST).

La vignette sous le canvas montre l'image exacte reçue par le réseau.

## 3. Métriques et matrice de confusion

Mesuré sur les 10 000 images de test avec le modèle actuel (`web/public/model.onnx`) :

- **Précision globale : 99,55 %** (45 erreurs sur 10 000)
- Meilleur chiffre : 3 (rappel 99,8 %). Plus faible : 9 (rappel 98,9 %, souvent pris pour un 4).

![Matrice de confusion](docs/confusion.png)

Pour régénérer : `cd training && python evaluate.py`.

## 4. Architecture technique : PyTorch → ONNX → navigateur

```
PyTorch (train.py)  →  model.onnx  →  onnxruntime-web (WASM)  →  React
   entraînement          export        inférence dans le          dessin,
   MNIST + GPU          + sorties      navigateur (model.js)      barres,
                       intermédiaires                             Neural view
```

1. `train.py` entraîne (GPU conseillé, ex. Colab) et exporte en ONNX (`image` → `scores`, batch variable).
2. `expose_activations.py` ajoute au graphe trois sorties (`act1`, `act2`, `hidden`) pour la Neural view. Pas besoin de réentraîner : `python expose_activations.py chemin.onnx` suffit sur un modèle existant.
3. `web/src/model.js` charge le modèle une seule fois, lance l'inférence et applique le softmax.
4. L'inférence se déclenche 150 ms après le dernier trait : la prédiction est toujours en direct.

## 5. Neural view

Sous les probabilités, trois lignes d'images montrent les activations du réseau pour le dessin en cours (clair = neurone très actif) :

- **Couche 1** : 32 cartes 13×13, détecteurs de traits (bords, courbes).
- **Couche 2** : 64 cartes 5×5, détecteurs de formes.
- **Couche dense** : 128 neurones qui « votent » pour le chiffre final.

Code : [web/src/NeuralView.jsx](web/src/NeuralView.jsx).

## 6. Quelques erreurs intéressantes

![Erreurs les plus confiantes](docs/errors.png)

Les erreurs les plus sûres d'elles sont presque toujours des chiffres ambigus, même pour un humain :

- Un « 9 » à la boucle minuscule, lu comme un 4 (100 %). C'est la confusion la plus fréquente : 9 → 4, 7 fois.
- Un « 7 » à barre fine, lu comme un 2 (6 fois) ; un « 6 » écrasé, lu comme un 4.
- Un « 8 » rempli (boucles collées), lu comme un 9.

Le réseau se trompe donc avec **beaucoup de confiance** (jusqu'à 100 %) : un softmax élevé ne veut pas dire « juste ».

## Entraîner

```
cd training
pip install -r requirements.txt
python train.py                                  # MNIST, 12 epochs
python train.py --epochs 40 --dataset emnist     # plus de données (GPU conseillé)
```

Le modèle est écrit dans `web/public/model.onnx` (ou `--output chemin.onnx`).
