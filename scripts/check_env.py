"""Phase 0 gate, GPU half: run a training-shaped step on the GPU and report memory."""

import sys

import torch


def main() -> int:
    print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
    if not torch.cuda.is_available():
        print("FAIL: no CUDA GPU visible to PyTorch")
        return 1
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GB")

    model = torch.nn.Sequential(
        torch.nn.Conv2d(12, 64, 3, padding=1),
        torch.nn.GELU(),
        torch.nn.Conv2d(64, 64, 3, padding=1),
        torch.nn.GELU(),
        torch.nn.Conv2d(64, 15, 1),
    ).cuda()
    x = torch.randn(16, 12, 100, 240, device="cuda")  # one batch on the project grid
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(x).square().mean()
    loss.backward()
    print(f"forward and backward OK, peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
