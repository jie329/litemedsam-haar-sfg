"""Run a real CUDA FP16 forward, scaled backward and update on the selected card."""
import platform
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src import OFFICIAL, WEIGHTS
from src.utils.runtime import amp, cuda_device
from src.utils.seed import seed_everything


def main():
    print("OS:", platform.platform())
    print("Python:", platform.python_version(), sys.executable)
    print("PyTorch:", torch.__version__, "CUDA runtime:", torch.version.cuda,
          "cuDNN:", torch.backends.cudnn.version())
    for name in ("torchvision", "timm", "numpy", "scipy", "PyYAML", "Pillow", "matplotlib"):
        print(name, metadata.version(name))
    print("thop:", "available" if util.find_spec("thop") else "optional, absent")
    print("Official source:", (OFFICIAL / "tiny_vit_sam.py").is_file(),
          "checkpoint:", WEIGHTS.is_file())
    try:
        print(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        print("nvidia-smi unavailable")
    device = cuda_device()
    seed_everything(42)
    prop = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info()
    print(f"CUDA:0 {prop.name} | CC {prop.major}.{prop.minor} | "
          f"total {total/2**30:.3f} GiB | free {free/2**30:.3f} GiB")
    layer = torch.nn.Linear(128, 32).to(device)
    opt = torch.optim.SGD(layer.parameters(), lr=0.01)
    before = layer.weight.detach().clone()
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    x = torch.randn(16, 128, device=device)
    with amp():
        y = layer(x)
        loss = y.float().square().mean()
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize()
    if (y.dtype != torch.float16 or not torch.isfinite(loss) or
            not torch.isfinite(layer.weight).all() or torch.equal(before, layer.weight)):
        raise RuntimeError("CUDA FP16 AMP sanity check failed")
    print("PASS | FP16 AMP forward, GradScaler backward and parameter update")
    if "4060" not in prop.name or total < 7.5 * 2**30:
        print("WARNING: selected device differs from the RTX 4060 8 GiB target.")


if __name__ == "__main__":
    main()
