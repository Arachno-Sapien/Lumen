"""Export the vision models to ONNX so the runtime never needs PyTorch (AGENTS.md rule 4).

    uv run --group export python scripts/export_vision.py
Writes data/models/rfdetr-nano/rfdetr-nano.onnx and data/models/dinov2-small.onnx.
"""
from pathlib import Path

import torch

MODELS = Path(__file__).resolve().parent.parent / "data" / "models"


class Dinov2Embed(torch.nn.Module):
    """Pixels in, L2-normalized 384-d CLS embedding out (what teach mode stores)."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, pixels):
        return torch.nn.functional.normalize(self.backbone(pixel_values=pixels).pooler_output, dim=-1)


def main() -> None:
    from rfdetr import RFDETRNano

    out = MODELS / "rfdetr-nano"
    out.mkdir(parents=True, exist_ok=True)
    RFDETRNano().export(output_dir=str(out))
    print("rfdetr-nano ->", sorted(p.name for p in out.iterdir()))

    from transformers import AutoModel

    model = Dinov2Embed(AutoModel.from_pretrained("facebook/dinov2-small").eval())
    path = MODELS / "dinov2-small.onnx"
    torch.onnx.export(model, (torch.randn(1, 3, 224, 224),), str(path), input_names=["pixels"],
                      output_names=["embedding"], dynamic_axes={"pixels": {0: "batch"}}, opset_version=17,
                      dynamo=False)  # classic exporter: avoids the onnxscript dependency
    print("dinov2-small ->", path, round(path.stat().st_size / 2**20), "MB")


if __name__ == "__main__":
    main()
