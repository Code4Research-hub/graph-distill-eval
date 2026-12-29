"""A CPU-only emulation of the CUDA device rules that bit DisCo on Kaggle. Tensors get a python flag `_fakegpu` ('lives on the GPU'); a TorchFunctionMode
checks every torch op: mixing flagged and unflagged non-scalar tensors raises like CUDA does, indexing a CPU tensor with GPU indices raises the exact
torch message, `.numpy()` on a flagged tensor raises, `.cpu()` unflags, `.cuda()` / `.to('cuda')` / device='cuda' flag the result. Setitem / copy_ across
'devices' are allowed (as on CUDA). Not a GPU: it cannot find memory or kernel problems, only device placement mistakes."""
import contextlib
import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

_ALLOW_CROSS = {"__setitem__", "copy_", "set_", "to", "cpu", "cuda", "numpy", "tolist", "item"}


def is_gpu(t):
    return isinstance(t, torch.Tensor) and getattr(t, "_fakegpu", False)


def _tensors(obj, out):
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            _tensors(o, out)
    elif isinstance(obj, dict):
        for o in obj.values():
            _tensors(o, out)


def _wants_cuda(x):
    if isinstance(x, str):
        return x.startswith("cuda")
    if isinstance(x, torch.device):
        return x.type == "cuda"
    if isinstance(x, (list, tuple)):
        return any(_wants_cuda(i) for i in x)
    return False


def _to_cpu_dev(x):
    if isinstance(x, str) and x.startswith("cuda"):
        return "cpu"
    if isinstance(x, torch.device) and x.type == "cuda":
        return torch.device("cpu")
    return x


def _flag(ret):
    ts = []
    _tensors(ret, ts)
    for t in ts:
        t._fakegpu = True
    return ret


class FakeGpuMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        name = getattr(func, "__name__", str(func))
        if name == "__get__" and getattr(getattr(func, "__self__", None), "__name__", "") == "device":                      # Tensor.device on a flagged tensor
            return torch.device("cuda", 0) if is_gpu(args[0]) else func(*args, **kwargs)
        ts = []
        _tensors(args, ts); _tensors(kwargs, ts)
        big = [t for t in ts if t.dim() > 0 or name in ("__getitem__",)]
        flags = [is_gpu(t) for t in big]
        want_cuda = _wants_cuda(list(args[1:]) if name in ("to",) else []) or _wants_cuda(kwargs.get("device"))
        if name == "numpy" and is_gpu(args[0]):
            raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")
        if name == "__getitem__":
            data, idx = args[0], args[1]
            it = []
            _tensors(idx, it)
            if any(is_gpu(i) for i in it) and not is_gpu(data):
                raise RuntimeError("indices should be either on cpu or on the same device as the indexed tensor (cpu)")
        elif name not in _ALLOW_CROSS and flags and any(flags) and not all(flags):
            raise RuntimeError(f"Expected all tensors to be on the same device, but found at least two devices (fake cuda:0 and cpu)! in {name}")
        args2 = tuple(_to_cpu_dev(a) for a in args)
        if "device" in kwargs:
            kwargs["device"] = _to_cpu_dev(kwargs["device"])
        if name == "cuda":
            ret = args[0].detach().clone() if not args[0].requires_grad else args[0].clone()
            return _flag(ret)
        if name == "cpu":
            ret = func(*args2, **kwargs)
            r = ret.detach().clone() if is_gpu(args[0]) else ret
            if is_gpu(r):
                r._fakegpu = False
            return r
        ret = func(*args2, **kwargs)
        if name in ("__setitem__", "copy_"):
            return ret
        if want_cuda or any(is_gpu(t) for t in ts if t.dim() > 0) or (any(is_gpu(t) for t in ts) and not any(t.dim() > 0 for t in ts)):
            _flag(ret)
        return ret


def _module_cuda(self, *a, **k):
    for p in self.parameters():
        p._fakegpu = True
    for b in self.buffers():
        b._fakegpu = True
    return self


@contextlib.contextmanager
def fake_gpu():
    sv = (nn.Module.cuda, nn.Module.to, torch.cuda.is_available, torch.cuda.set_device, torch.cuda.reset_peak_memory_stats,
          torch.cuda.max_memory_allocated, torch.cuda.manual_seed_all, torch.cuda.manual_seed, nn.Parameter, torch.cuda.is_current_stream_capturing)
    orig_to = nn.Module.to

    def mod_to(self, *a, **k):
        if _wants_cuda(list(a)) or _wants_cuda(k.get("device")):
            return _module_cuda(self)
        return orig_to(self, *a, **k)

    class FakeParameter(nn.Parameter):
        def __new__(cls, data=None, requires_grad=True):
            p = super().__new__(cls, data, requires_grad)
            p._fakegpu = is_gpu(data)
            return p

    nn.Module.cuda, nn.Module.to = _module_cuda, mod_to
    torch.cuda.is_available = lambda: True
    torch.cuda.set_device = lambda *a, **k: None
    torch.cuda.reset_peak_memory_stats = lambda *a, **k: None
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    torch.cuda.manual_seed_all = lambda *a, **k: None
    torch.cuda.manual_seed = lambda *a, **k: None
    nn.Parameter = FakeParameter
    torch.cuda.is_current_stream_capturing = lambda: False
    try:
        with FakeGpuMode():
            yield
    finally:
        (nn.Module.cuda, nn.Module.to, torch.cuda.is_available, torch.cuda.set_device, torch.cuda.reset_peak_memory_stats,
         torch.cuda.max_memory_allocated, torch.cuda.manual_seed_all, torch.cuda.manual_seed, nn.Parameter, torch.cuda.is_current_stream_capturing) = sv
