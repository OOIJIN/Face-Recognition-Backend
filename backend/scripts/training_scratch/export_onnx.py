from __future__ import annotations

import argparse
from pathlib import Path

import torch

from iresnet import IResNet


def _infer_layers_from_state(state: dict) -> tuple[int, int, int, int]:
    """Infer IResNet block counts from saved backbone keys."""
    backbone = state.get("backbone", state)

    def block_count(layer_name: str) -> int:
        indices = []
        for key in backbone.keys():
            if key.startswith(f"{layer_name}."):
                part = key.split(".")[1]
                if part.isdigit():
                    indices.append(int(part))
        return (max(indices) + 1) if indices else 0

    return (
        block_count("layer1"),
        block_count("layer2"),
        block_count("layer3"),
        block_count("layer4"),
    )


def parse_args():
    p = argparse.ArgumentParser("Export trained ArcFace backbone to ONNX")
    p.add_argument("--ckpt", type=str, default="data/outputs_final/arcface_ir18_best.pth")
    p.add_argument("--out", type=str, default="models/arcface_scratch_ir18.onnx")
    p.add_argument(
        "--layers",
        type=str,
        default="",
        help="Optional IResNet layers, e.g. 3,4,6,3. Auto-detected from checkpoint when omitted.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]

    ckpt_path = project_root / args.ckpt
    out_path = project_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    assert ckpt_path.exists(), f"Missing ckpt: {ckpt_path}"

    state = torch.load(ckpt_path, map_location="cpu")
    emb_dim = int(state.get("emb_dim", 512))
    if args.layers.strip():
        layers = tuple(int(x.strip()) for x in args.layers.split(","))
    else:
        layers = _infer_layers_from_state(state)
    print(f"Using IResNet layers={layers}, emb_dim={emb_dim}")

    model = IResNet(layers=layers, embedding_size=emb_dim, dropout=0.0).eval()
    model.load_state_dict(state["backbone"], strict=True)

    dummy = torch.randn(1, 3, 112, 112, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
    )

    print("Exported ONNX:", out_path)
    print("NOTE: Preprocess must be BGR with (img-127.5)/127.5 and NCHW float32, exactly like your yolo_arcface_infer.py")


if __name__ == "__main__":
    main()