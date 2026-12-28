#!/usr/bin/env bash
# Usage: bash verify-server.sh [cpu|cuda|cuda:0] [path/to/checkpoint.pt]
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONPATH="$PWD/restormer"
device=${1:-cpu}

python - "$device" "${2:-}" <<'PY'
from pathlib import Path
import sys
import torch
import torchvision
from compositional.train import initialize, load_stage

device = torch.device(sys.argv[1])
print("torch", torch.__version__, "torchvision", torchvision.__version__, "device", device)
torch.set_num_threads(2)
if device.type == "cuda":
    print(torch.cuda.get_device_name(device))
torch.manual_seed(42)
x = torch.rand(1, 3, 32, 32, device=device)
default = Path("runs/div2k-nbl/NBL.pt")
with torch.no_grad():
    if sys.argv[2] or default.is_file():
        checkpoint = Path(sys.argv[2]) if sys.argv[2] else default
        system, _ = load_stage(checkpoint, device)
        restored, route, _ = system.predict(x)
        print("Checkpoint loaded", checkpoint, "route", route)
    else:
        system, _ = initialize(None, True, device)
        restored = system.model(x, adapter_id=-1)
        print("No checkpoint supplied. Tested the tiny backbone with a synthetic input.")
    if restored.shape != x.shape or not torch.isfinite(restored).all():
        raise RuntimeError("Invalid restoration output")
print("Device forward pass OK")
PY

python -m unittest discover -s tests -v
