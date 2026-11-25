"""Entraine un petit CNN sur MNIST puis exporte le modele en ONNX."""
from pathlib import Path

import torch
from torch import nn
from torchvision import datasets, transforms

EPOCHS = 3
BATCH_SIZE = 64
# Le fichier ONNX va directement dans le site web
OUTPUT = Path(__file__).parent.parent / "web" / "public" / "model.onnx"


class Net(nn.Module):
    """Entree : image 1x28x28. Sortie : 10 scores (un par chiffre)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2),   # -> 16x13x13
            nn.Conv2d(16, 32, 3), nn.ReLU(), nn.MaxPool2d(2),  # -> 32x5x5
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32 * 5 * 5, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


def load_data():
    # ToTensor met les pixels entre 0 et 1 (pas d'autre normalisation,
    # comme ca le navigateur n'a qu'a diviser par 255)
    tf = transforms.ToTensor()
    folder = Path(__file__).parent / "data"
    train = datasets.MNIST(folder, train=True, download=True, transform=tf)
    test = datasets.MNIST(folder, train=False, download=True, transform=tf)
    return (
        torch.utils.data.DataLoader(train, batch_size=BATCH_SIZE, shuffle=True),
        torch.utils.data.DataLoader(test, batch_size=1000),
    )


def accuracy(model, loader):
    model.eval()
    good = 0
    with torch.no_grad():
        for x, y in loader:
            good += (model(x).argmax(1) == y).sum().item()
    return good / len(loader.dataset)


def main():
    train_loader, test_loader = load_data()
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()
            optimizer.step()
        print(f"epoch {epoch}: test accuracy = {accuracy(model, test_loader):.4f}")

    # Export ONNX : batch variable, image 1x1x28x28
    model.eval()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.zeros(1, 1, 28, 28),
        OUTPUT,
        input_names=["image"],
        output_names=["scores"],
        dynamic_axes={"image": {0: "batch"}, "scores": {0: "batch"}},
        dynamo=False,
    )
    print(f"modele exporte : {OUTPUT}")


if __name__ == "__main__":
    main()
