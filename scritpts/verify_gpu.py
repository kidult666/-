"""Run a genuine CUDA forward/backward smoke test without downloading models."""
import json
from pathlib import Path
import torch

print('Python executable:', __import__('sys').executable)
print('PyTorch:', torch.__version__)
print('CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable; GPU installation is not verified')
print('GPU:', torch.cuda.get_device_name(0))
print('GPU capability:', torch.cuda.get_device_capability(0))
print('Built architectures:', torch.cuda.get_arch_list())
torch.manual_seed(42)
x = torch.randn(512, 512, device='cuda', requires_grad=True)
loss = (x @ x).square().mean()
loss.backward()
torch.cuda.synchronize()
assert torch.isfinite(loss).item()
assert x.grad is not None and torch.isfinite(x.grad).all().item()
print('CUDA matrix multiply and backward: PASS')
result = dict(torch=torch.__version__, cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(0),
              capability=torch.cuda.get_device_capability(0),
              forward_backward='PASS', loss=loss.item())
path = Path(__file__).resolve().parents[1] / 'artifacts/environment/gpu-verification.json'
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(result, indent=2), encoding='utf-8')
