"""Entraine un petit CNN sur MNIST puis exporte le modele en ONNX."""
import argparse
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision import datasets, transforms

from expose_activations import expose

BATCH_SIZE = 128
# Par defaut, le fichier ONNX va directement dans le site web
DEFAULT_OUTPUT = Path(__file__).parent.parent / "web" / "public" / "model.onnx"
# GPU si disponible (Colab), sinon processeur
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Net(nn.Module):
    """Entree : image 1x28x28. Sortie : 10 scores (un par chiffre)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),   # -> 32x13x13
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),  # -> 64x5x5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 128), nn.ReLU(),
            nn.Dropout(0.3),  # evite d'apprendre par coeur
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def maybe_thicken(img):
    """Une fois sur deux, epaissit le trait (le pinceau du site est plus gros)."""
    if torch.rand(1).item() < 0.5:
        img = torch.nn.functional.max_pool2d(img, 3, stride=1, padding=1)
    return img


def load_data(dataset):
    # ToTensor met les pixels entre 0 et 1 (pas d'autre normalisation,
    # comme ca le navigateur n'a qu'a diviser par 255)
    to_tensor = transforms.ToTensor()
    # Entrainement : on deforme un peu les images (rotation, decalage, zoom,
    # inclinaison) pour que le modele reconnaisse aussi les dessins "a la main"
    steps = []
    if dataset == "emnist":
        # Les images EMNIST sont couchees sur le cote : on les remet droites
        steps.append(transforms.Lambda(lambda img: img.transpose(Image.Transpose.TRANSPOSE)))
    train_tf = transforms.Compose(steps + [
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.1), shear=10),
        to_tensor,
        transforms.Lambda(maybe_thicken),
    ])
    folder = Path(__file__).parent / "data"
    test_tf = transforms.Compose(steps + [to_tensor])
    if dataset == "emnist":
        # EMNIST "digits" : 240 000 images d'entrainement (MNIST en a 60 000)
        train = datasets.EMNIST(folder, split="digits", train=True, download=True, transform=train_tf)
        test = datasets.EMNIST(folder, split="digits", train=False, download=True, transform=test_tf)
    else:
        train = datasets.MNIST(folder, train=True, download=True, transform=train_tf)
        test = datasets.MNIST(folder, train=False, download=True, transform=test_tf)
    # num_workers : plusieurs processus preparent les images pendant que le GPU calcule
    return (
        torch.utils.data.DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=2),
        torch.utils.data.DataLoader(test, batch_size=1000, num_workers=2),
    )


def accuracy(model, loader):
    model.eval()
    good = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            good += (model(x).argmax(1) == y).sum().item()
    return good / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--dataset", choices=["mnist", "emnist"], default="mnist")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    print(f"appareil : {DEVICE}")
    train_loader, test_loader = load_data(args.dataset)
    model = Net().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()
        print(f"epoch {epoch}: test accuracy = {accuracy(model, test_loader):.4f}")

    # Export ONNX : batch variable, image 1x1x28x28
    model = model.cpu().eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.zeros(1, 1, 28, 28),
        args.output,
        input_names=["image"],
        output_names=["scores"],
        dynamic_axes={"image": {0: "batch"}, "scores": {0: "batch"}},
        dynamo=False,
    )
    expose(args.output)  # ajoute les sorties pour la Neural view
    print(f"modele exporte : {args.output}")


if __name__ == "__main__":
    main()
