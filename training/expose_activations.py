"""Ajoute au modele ONNX les sorties intermediaires utilisees par la Neural view.

Pas besoin de reentrainer : on ajoute juste des sorties au graphe existant.
  act1   : 32 cartes 13x13 (apres le 1er bloc conv)
  act2   : 64 cartes 5x5   (apres le 2e bloc conv)
  hidden : 128 neurones de la couche cachee
"""
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

EXTRA = {
    "act1": ("/features/features.2/MaxPool_output_0", [1, 32, 13, 13]),
    "act2": ("/features/features.5/MaxPool_output_0", [1, 64, 5, 5]),
    "hidden": ("/classifier/classifier.2/Relu_output_0", [1, 128]),
}


def expose(path):
    model = onnx.load(path)
    existing = {o.name for o in model.graph.output}
    for name, (tensor, shape) in EXTRA.items():
        if name in existing:
            continue
        # Identity : copie le tenseur interne vers une vraie sortie
        model.graph.node.append(helper.make_node("Identity", [tensor], [name]))
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    onnx.checker.check_model(model)
    onnx.save(model, path)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent / "web" / "public" / "model.onnx"
    expose(target)
    print(f"sorties ajoutees : {target}")
