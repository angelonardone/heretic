# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Support for models whose MoE experts are stored as a single fused 3D parameter
(e.g. Qwen4-MoE in Transformers 5: `mlp.experts.down_proj` has shape
(num_experts, hidden_size, intermediate_size)), and for keeping very large
lookup tables (e.g. the Qwen4 n-gram/PLE embedding) resident in CPU memory.

PEFT's LoRA layers only wrap `nn.Linear`-like modules, so fused experts cannot be
modified through adapters. Instead, they are modified in place, and their original
values are restored from a disk backup (memory-mapped, so it does not count
against the process's committed memory) when the model is reset.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from torch.nn import Module, Parameter


def is_fused_experts(module: Any) -> bool:
    down_proj = getattr(module, "down_proj", None)
    return (
        isinstance(module, Module)
        and isinstance(down_proj, Parameter)
        and down_proj.dim() == 3
    )


class FusedExpertsBackup:
    """
    Keeps the original `down_proj` of every fused experts module that has been
    modified, so that the model can be restored before the next trial.
    """

    def __init__(self, directory: str):
        self.directory = directory
        self.saved: dict[int, str] = {}  # id(module) -> file
        self.modules: dict[int, Module] = {}
        self.dirty: set[int] = set()

    def ensure_saved(self, module: Module) -> None:
        key = id(module)
        if key in self.saved:
            return
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, f"experts_{len(self.saved):04d}.safetensors")
        tensor = cast_param(module).detach().to("cpu").contiguous()
        save_file({"down_proj": tensor}, path)
        del tensor
        self.saved[key] = path
        self.modules[key] = module

    def mark_dirty(self, module: Module) -> None:
        self.dirty.add(id(module))

    def restore(self) -> int:
        restored = 0
        for key in sorted(self.dirty):
            module = self.modules[key]
            param = cast_param(module)
            with safe_open(self.saved[key], framework="pt", device="cpu") as f:
                original = f.get_tensor("down_proj")
            param.data.copy_(original.to(param.device, non_blocking=False))
            restored += 1
        self.dirty.clear()
        return restored

    def forget_modules(self) -> None:
        # Called after a full model reload: the files remain valid backups of the
        # original weights, but they now belong to new module objects.
        self.saved.clear()
        self.modules.clear()
        self.dirty.clear()


def cast_param(module: Module) -> Parameter:
    return module.down_proj  # ty: ignore[invalid-return-type]


@torch.no_grad()
def ablate_fused_experts(
    module: Module,
    v: Tensor,
    weight: float,
    row_normalization: str,
) -> None:
    """
    Applies directional ablation with the given weight to every expert's
    down projection, using the same math as Heretic's LoRA path:

    * "none": W' = W - weight * v (v^T W)
    * "pre":  W' = W - weight * diag(|W_i|) v (v^T W_n), with W_n row-normalized W
    * "full": W' = |W_i| * normalize(W_n - weight * v (v^T W_n))
              (norm-preserving; applied exactly here, whereas the LoRA path
              approximates the resulting delta with a low-rank SVD)

    Each expert matrix has shape (hidden_size, intermediate_size), i.e. (d_out, d_in),
    and v is the (d_out,) residual direction.
    """
    param = cast_param(module)
    v = v.to(param.device, torch.float32)

    # One expert at a time would be slow; the whole layer at once needs about
    # 4 x 4 bytes per element of transient memory (~4 GiB for 256 x 2048 x 512).
    # Process in chunks to bound it.
    num_experts = param.shape[0]
    chunk = max(1, num_experts // 8)

    for start in range(0, num_experts, chunk):
        end = min(num_experts, start + chunk)
        W = param.data[start:end].to(torch.float32)  # (e, out, in)

        if row_normalization == "none":
            vTW = torch.einsum("o,eoi->ei", v, W)
            W = W - weight * torch.einsum("o,ei->eoi", v, vTW)
        else:
            row_norms = torch.linalg.vector_norm(W, dim=2, keepdim=True)
            W_n = F.normalize(W, p=2, dim=2)
            vTW = torch.einsum("o,eoi->ei", v, W_n)
            delta = -weight * torch.einsum("o,ei->eoi", v, vTW)
            if row_normalization == "pre":
                W = W + row_norms * delta
            else:  # "full"
                W = F.normalize(W_n + delta, p=2, dim=2) * row_norms

        param.data[start:end] = W.to(param.dtype)
        del W

    if param.is_cuda:
        torch.cuda.synchronize(param.device)


def _map_file(path: str, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> Parameter:
    numel = 1
    for d in shape:
        numel *= d
    expected = numel * torch.empty((), dtype=dtype).element_size()
    actual = os.path.getsize(path)
    if actual != expected:
        raise RuntimeError(
            f"file_backed_params: {path} has {actual} bytes, but {name} "
            f"{list(shape)} {dtype} needs {expected}"
        )
    # shared=True: a file-backed mapping, so its pages never count as committed
    # memory (a private copy-on-write mapping would, on Windows).
    mapped = torch.from_file(path, shared=True, size=numel, dtype=dtype).view(shape)
    param = Parameter(mapped, requires_grad=False)
    # Tell Transformers' init functions to leave it alone (they would overwrite the file).
    param._is_hf_initialized = True  # ty: ignore[unresolved-attribute]
    return param


@contextlib.contextmanager
def file_backed_loading(files: dict[str, str]):
    """
    While active, `from_pretrained` fills the given parameters, which must be missing
    from the checkpoint, with CPU tensors memory-mapped from raw files, instead of
    allocating and randomly initializing them.
    """
    if not files:
        yield
        return

    from transformers import PreTrainedModel

    original = PreTrainedModel._move_missing_keys_from_meta_to_device

    def patched(self, missing_keys, *args, **kwargs):
        missing = set(missing_keys)
        for name, path in files.items():
            if name not in missing:
                raise RuntimeError(
                    f"file_backed_params: {name} is not missing from the checkpoint; "
                    "use a checkpoint without it, or it would be loaded twice"
                )
            owner_name, _, leaf = name.rpartition(".")
            owner = self.get_submodule(owner_name) if owner_name else self
            current = getattr(owner, leaf)
            setattr(owner, leaf, _map_file(path, name, tuple(current.shape), current.dtype))
        return original(self, missing - set(files), *args, **kwargs)

    PreTrainedModel._move_missing_keys_from_meta_to_device = patched  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        PreTrainedModel._move_missing_keys_from_meta_to_device = original  # ty: ignore[invalid-assignment]


def _same_file(a: str | None, b: str) -> bool:
    if not a:
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def check_file_backed_params(model: Module, files: dict[str, str]) -> list[str]:
    """
    After loading (and after pin_modules_to_cpu), makes sure every file-backed parameter
    is still the mapped CPU tensor, re-mapping it if something replaced it.
    """
    report = []
    for name, path in files.items():
        owner_name, _, leaf = name.rpartition(".")
        owner = model.get_submodule(owner_name) if owner_name else model
        current = getattr(owner, leaf)
        shape, dtype = tuple(current.shape), current.dtype
        backed = (
            not current.is_meta
            and current.device.type == "cpu"
            and _same_file(getattr(current.untyped_storage(), "filename", None), path)
        )
        if backed:
            how = "mapped"
        else:
            # Something replaced or copied it during loading: map it again, so that
            # the copy (if any) is released and the pages are file-backed.
            setattr(owner, leaf, _map_file(path, name, shape, dtype))
            how = "re-mapped (it had been moved or copied while loading)"
        size = os.path.getsize(path)
        report.append(f"{name}: {list(shape)} {dtype}, {size / 2**30:.1f} GiB {how} from {path}")
    return report


def pin_modules_to_cpu(model: Module, names: list[str]) -> list[str]:
    """
    Makes sure the named modules really live (and run) on the CPU.

    When a device map assigns a module to "cpu" while the rest of the model is on
    a GPU, Accelerate may install hooks that move the module's weights to the GPU
    on every forward pass ("offloading"). For a multi-GB lookup table that both
    defeats the purpose and fails Heretic's residency check. Here the hooks are
    removed and any offloaded (meta) parameters are materialized on the CPU.
    The module's own forward must handle moving its inputs/outputs (the Qwen4
    n-gram embedding does: it looks up on the table's device and moves the result
    back).
    """
    try:
        from accelerate.hooks import remove_hook_from_module
    except ImportError:  # pragma: no cover
        remove_hook_from_module = None

    modules = dict(model.named_modules())
    report = []

    for name in names:
        module = modules.get(name)
        if module is None:
            raise KeyError(f"cpu_modules: module '{name}' not found in the model")

        hook = getattr(module, "_hf_hook", None)
        weights_map = getattr(hook, "weights_map", None) if hook is not None else None

        if remove_hook_from_module is not None:
            remove_hook_from_module(module, recurse=True)

        for param_name, param in list(module.named_parameters(recurse=True)):
            if param.is_meta:
                if weights_map is None or param_name not in weights_map:
                    raise RuntimeError(
                        f"cpu_modules: '{name}.{param_name}' is offloaded and its "
                        "weights could not be recovered"
                    )
                value = weights_map[param_name]
                owner_name, _, leaf = param_name.rpartition(".")
                owner = module.get_submodule(owner_name) if owner_name else module
                setattr(
                    owner,
                    leaf,
                    Parameter(value.to("cpu"), requires_grad=False),
                )
            elif param.device.type != "cpu":
                param.data = param.data.to("cpu")

        devices = {p.device.type for p in module.parameters()}
        size = sum(p.numel() * p.element_size() for p in module.parameters())
        report.append(f"{name}: {sorted(devices)}, {size / 2**30:.1f} GiB")

    return report
