"""Evalue le modele ONNX sur le test MNIST : precision, matrice de confusion, erreurs.

Les poids sont relus depuis le fichier ONNX (memes noms que dans Net).
Genere les images dans docs/ et affiche les chiffres pour le README.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from sklearn.metrics import confusion_matrix
from torchvision import datasets, transforms

from train import Net

ROOT = Path(__file__).parent.parent
MODEL = ROOT / "web" / "public" / "model.onnx"
DOCS = ROOT / "docs"


def load_net():
    net = Net()
    weights = {w.name: torch.from_numpy(numpy_helper.to_array(w).copy()) for w in onnx.load(MODEL).graph.initializer}
    net.load_state_dict(weights)
    return net.eval()


def main():
    DOCS.mkdir(exist_ok=True)
    test = datasets.MNIST(Path(__file__).parent / "data", train=False, download=True, transform=transforms.ToTensor())
    x = torch.stack([img for img, _ in test])
    y = np.array([label for _, label in test])
    with torch.no_grad():
        scores = load_net()(x)
    probs = torch.softmax(scores, 1).numpy()
    pred = probs.argmax(1)

    print(f"precision : {(pred == y).mean():.4f} ({(pred != y).sum()} erreurs / {len(y)})")
    cm = confusion_matrix(y, pred)
    for d in range(10):
        tp = cm[d, d]
        print(f"chiffre {d}: precision {tp / cm[:, d].sum():.3f}  rappel {tp / cm[d].sum():.3f}")
    off = [(cm[i, j], i, j) for i in range(10) for j in range(10) if i != j]
    print("confusions les plus frequentes (vrai -> predit) :", sorted(off, reverse=True)[:6])

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(np.log1p(cm), cmap="Purples")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if np.log1p(cm[i, j]) > 4 else "black")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("predit"); ax.set_ylabel("vrai")
    ax.set_title("Matrice de confusion (test MNIST)")
    fig.tight_layout(); fig.savefig(DOCS / "confusion.png", dpi=130); plt.close(fig)

    # Les erreurs les plus "sures d'elles" : le reseau se trompe avec confiance
    wrong = np.where(pred != y)[0]
    worst = wrong[np.argsort(-probs[wrong, pred[wrong]])][:10]
    fig, axes = plt.subplots(2, 5, figsize=(8, 4.8))
    for ax, i in zip(axes.flat, worst):
        ax.imshow(x[i, 0], cmap="gray"); ax.axis("off")
        ax.set_title(f"vrai {y[i]} / predit {pred[i]}\n{probs[i, pred[i]] * 100:.0f}%", fontsize=8)
    fig.suptitle("Erreurs les plus confiantes", fontsize=10)
    fig.tight_layout(h_pad=2.5); fig.savefig(DOCS / "errors.png", dpi=130); plt.close(fig)
    print("erreurs affichees :", [(int(y[i]), int(pred[i]), round(float(probs[i, pred[i]]), 2)) for i in worst])


if __name__ == "__main__":
    main()
