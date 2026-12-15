"""Compare persistent CUDA encoder output to the upstream vision model on Linux."""

import argparse
import json
import struct
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="Exported .vision.bin sidecar")
    parser.add_argument("--encoder", default="build/qwen4-vision")
    args = parser.parse_args()

    import torch
    from safetensors import safe_open
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    with safe_open(args.weights, framework="pt") as f:
        config = Qwen4MoeVisionConfig(**json.loads(f.metadata()["vision_config"]))
        config._attn_implementation = "eager"
        model = Qwen4MoeVisionModel(config)
        model.load_state_dict({k.removeprefix("model.visual."): f.get_tensor(k) for k in f.keys()})
    model.eval().cuda()
    rng = np.random.default_rng(42)
    request = bytearray()
    expected = []
    for h, w in [(256, 256), (256, 384), (384, 256)]:
        image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        request.extend(struct.pack("<II", w, h))
        request.extend(image.tobytes())
        pixels = torch.from_numpy(image).cuda().float() / 127.5 - 1
        frames = pixels.permute(2, 0, 1).expand(2, -1, -1, -1)
        patches = frames.reshape(2, 3, h // 32, 2, 16, w // 32, 2, 16)
        patches = patches.permute(2, 5, 3, 6, 1, 0, 4, 7).reshape(-1, 1536)
        grid = torch.tensor([[1, h // 16, w // 16]], device="cuda")
        with torch.inference_mode():
            expected.append(model(patches, grid_thw=grid).pooler_output.cpu().numpy())

    result = subprocess.run([args.encoder, args.weights], input=request, stdout=subprocess.PIPE,
                            check=True, timeout=180)
    reference = np.concatenate(expected)
    actual = np.frombuffer(result.stdout, dtype="<f2").reshape(reference.shape).astype(np.float32)
    cosine = (actual * reference).sum(1) / (
        np.linalg.norm(actual, axis=1) * np.linalg.norm(reference, axis=1))
    print(f"{len(cosine)} visual tokens, minimum cosine: {cosine.min():.7f}")
    if not np.all(cosine >= 0.999):
        raise SystemExit("Visual embedding parity failed")


if __name__ == "__main__":
    main()
