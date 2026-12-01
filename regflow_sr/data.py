"""Validated HR cine loading and explicitly synthetic, continuous-scale degradation.

MAT layouts describe MATLAB's logical array, including for v7.3/HDF5 files.
NumPy files always use [T, H, W]. Scipy and h5py are imported only when needed.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


_SUFFIXES = {".mat", ".npy", ".npz"}
_HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


def _check_layout(layout: str) -> None:
    if layout not in {"HWT", "THW"}:
        raise ValueError("layout must be 'HWT' or 'THW'; NumPy files always use THW")


def _is_hdf5_mat(path: Path) -> bool:
    # Reading the header is inexpensive and avoids importing both MAT readers.
    with path.open("rb") as stream:
        header = stream.read(520)
    return (header.startswith(b"MATLAB 7.3")
            or header.startswith(_HDF5_SIGNATURE)
            or header[512:520] == _HDF5_SIGNATURE)


def _h5_dataset(path: Path, key: str, *, shape_only: bool):
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("MAT v7.3 input requires h5py; install the project requirements") from exc
    with h5py.File(path, "r") as file:
        if key not in file:
            raise ValueError(f"{path.name}: required key {key!r} is missing; no LR fallback is used")
        dataset = file[key]
        if not isinstance(dataset, h5py.Dataset):
            raise ValueError(f"{path.name}: {key!r} must be a numeric array, not a group")
        if dataset.dtype.kind not in "iuf":
            raise ValueError(f"{path.name}: {key!r} must contain real numeric values, not complex/object data")
        # MATLAB stores array dimensions in the reverse HDF5 order.
        if shape_only:
            return tuple(reversed(dataset.shape))
        return np.asarray(dataset).transpose(tuple(reversed(range(dataset.ndim))))


def _scipy_io():
    try:
        import scipy.io
    except ImportError as exc:
        raise ImportError("MAT input requires scipy; install the project requirements") from exc
    return scipy.io


def _logical_shape(shape, path: Path, layout: str) -> tuple[int, int, int]:
    if len(shape) != 3 or any(int(size) <= 0 for size in shape):
        raise ValueError(f"{path.name}: expected a nonempty 3D cine, got shape {tuple(shape)}")
    if path.suffix.lower() == ".mat" and layout == "HWT":
        return int(shape[2]), int(shape[0]), int(shape[1])
    return tuple(int(size) for size in shape)


def _npz_shape(path: Path, key: str):
    # Read only the .npy header inside the archive, without decompressing frames.
    member = key + ".npy"
    with zipfile.ZipFile(path, "r") as archive:
        if member not in archive.namelist():
            raise ValueError(f"{path.name}: required key {key!r} is missing; no LR fallback is used")
        with archive.open(member) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version in {(2, 0), (3, 0)}:
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"{path.name}: unsupported NumPy array format {version}")
            if dtype.kind not in "iuf":
                raise ValueError(f"{path.name}: {key!r} must contain real numeric values")
            return shape


def _cine_shape(path: Path, key: str, layout: str) -> tuple[int, int, int]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype.kind not in "iuf":
            raise ValueError(f"{path.name}: cine must contain real numeric values")
        shape = array.shape
    elif suffix == ".npz":
        shape = _npz_shape(path, key)
    elif suffix == ".mat":
        if _is_hdf5_mat(path):
            shape = _h5_dataset(path, key, shape_only=True)
        else:
            variables = {name: shape for name, shape, _ in _scipy_io().whosmat(str(path))}
            if key not in variables:
                raise ValueError(f"{path.name}: required key {key!r} is missing; no LR fallback is used")
            shape = variables[key]
    else:
        raise ValueError(f"Unsupported cine format: {suffix}")
    return _logical_shape(shape, path, layout)


def load_cine(path, key: str = "HR", layout: str = "HWT") -> np.ndarray:
    """Return an unnormalized, finite real float32 cine in [T, H, W] order.

    MAT defaults to logical [H, W, T]. NPY and NPZ always use [T, H, W];
    NPZ requires the named key (default HR). Complex values are rejected even
    when their imaginary component is zero: callers must define their own
    magnitude reconstruction instead of silently discarding phase here.
    """
    _check_layout(layout)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cine file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if key not in archive.files:
                raise ValueError(f"{path.name}: required key {key!r} is missing; no LR fallback is used")
            array = archive[key]
    elif suffix == ".mat":
        if _is_hdf5_mat(path):
            array = _h5_dataset(path, key, shape_only=False)
        else:
            data = _scipy_io().loadmat(str(path), variable_names=[key], squeeze_me=False)
            if key not in data:
                raise ValueError(f"{path.name}: required key {key!r} is missing; no LR fallback is used")
            array = data[key]
    else:
        raise ValueError(f"Unsupported cine format {suffix!r}; use .mat, .npy, or .npz")

    array = np.asarray(array)
    _logical_shape(array.shape, path, layout)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{path.name}: cine must contain real numeric values, not complex/object data")
    if not np.isfinite(array).all():
        raise ValueError(f"{path.name}: cine contains NaN or infinite values")
    if suffix == ".mat" and layout == "HWT":
        array = np.transpose(array, (2, 0, 1))
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{path.name}: cine values cannot be represented as finite float32")
    return array


def read_manifest(root, list_file) -> list[Path]:
    """Resolve a frozen manifest to unique existing paths contained in root.

    Each nonblank, non-comment line is a relative file name. Names without an
    extension get '.mat', matching the project's original list convention.
    The manifest itself can live outside root. No split is generated or shuffled.
    """
    root = Path(root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Data root does not exist or is not a directory: {root}")
    manifest = Path(list_file)
    if not manifest.is_file():
        raise FileNotFoundError(f"Frozen manifest does not exist: {manifest}")
    paths, seen = [], set()
    for line_number, raw in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        name = raw.strip()
        if not name or name.startswith("#"):
            continue
        if "\x00" in name or "\\" in name:
            raise ValueError(f"Manifest line {line_number}: use a safe POSIX relative path")
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Manifest line {line_number}: absolute paths and '..' are forbidden")
        if not relative.suffix:
            relative = relative.with_suffix(".mat")
        if relative.suffix.lower() not in _SUFFIXES:
            raise ValueError(f"Manifest line {line_number}: unsupported cine extension")
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Manifest line {line_number}: path or symlink escapes the data root") from exc
        if path in seen:
            raise ValueError(f"Manifest line {line_number}: duplicate cine entry {relative.as_posix()!r}")
        if not path.is_file():
            raise FileNotFoundError(f"Manifest line {line_number}: missing cine {relative.as_posix()!r}")
        seen.add(path)
        paths.append(path)
    if not paths:
        raise ValueError("Frozen manifest contains no cine files")
    return paths


def _nonnegative_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


class CineFrames(Dataset):
    """Frames from a supplied split, normalized once per whole HR cine.

    patch_size=0/None disables cropping. Positive patch_size makes a random
    square crop, controlled by PyTorch's RNG/worker seeds. max_frames limits
    the total frame count in manifest/time order (0 means all frames). Only
    one complete cine is cached per dataset/worker, and HR is never fabricated.
    """

    def __init__(self, root, list_file, key: str = "HR", layout: str = "HWT",
                 patch_size=128, max_frames: int = 0, condition_mode="center"):
        validate_condition_mode(condition_mode)
        self.condition_mode = condition_mode
        _check_layout(layout)
        self.root = Path(root).resolve()
        self.key, self.layout = key, layout
        self.patch_size = 0 if patch_size is None else _nonnegative_integer(patch_size, "patch_size")
        max_frames = _nonnegative_integer(max_frames, "max_frames")
        self.files = read_manifest(self.root, list_file)
        self.samples: list[tuple[Path, int]] = []
        self._shapes = {}
        self._cache_path = None
        self._cache_cine = None
        for path in self.files:
            frames, height, width = _cine_shape(path, key, layout)
            if self.patch_size and min(height, width) < self.patch_size:
                raise ValueError(f"{path.name}: spatial size {(height, width)} is smaller than "
                                 f"patch_size={self.patch_size}; use a smaller patch or patch_size=0")
            self._shapes[path] = (frames, height, width)
            take = frames if not max_frames else min(frames, max_frames - len(self.samples))
            self.samples.extend((path, frame) for frame in range(take))
            if max_frames and len(self.samples) >= max_frames:
                break

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, frame = self.samples[index]
        if self._cache_path != path:
            cine = load_cine(path, key=self.key, layout=self.layout)
            if cine.shape != self._shapes[path]:
                raise ValueError(f"{path.name}: cine shape changed after dataset initialization")
            denominator = float(np.max(np.abs(cine)))
            self._cache_cine = cine / denominator if denominator > 0 else cine
            self._cache_path = path
        # Copy so callers cannot mutate the cached cine or a readonly mmap.
        indices = window_indices(len(self._cache_cine), self.condition_mode)[frame]
        hr_window = torch.from_numpy(self._cache_cine[indices].copy())
        hr = hr_window[1:2]
        if self.patch_size:
            height, width = hr.shape[-2:]
            top = int(torch.randint(height - self.patch_size + 1, ()).item())
            left = int(torch.randint(width - self.patch_size + 1, ()).item())
            hr_window = hr_window[:, top:top + self.patch_size, left:left + self.patch_size].contiguous()
            hr = hr_window[1:2]
        return {"hr": hr, "hr_center": hr, "hr_window": hr_window, "name": path.relative_to(self.root).as_posix(), "frame": frame}


def make_lr(hr: torch.Tensor, scale, mode: str = "bicubic"):
    """Create a synthetic LR tensor and return actual (height, width) scales.

    Supports gray [1,H,W] or [B,1,H,W] inputs. Nominal scale must be finite
    and >=1. Integer LR dimensions are round(H/scale), round(W/scale); invalid
    sizes fail instead of silently clamping. Fourier mode crops the FFT of an
    image, not acquired multi-coil k-space, and preserves constant brightness.
    """
    if not isinstance(hr, torch.Tensor) or hr.ndim not in (3, 4):
        raise ValueError("hr must be a gray Tensor with shape [1,H,W] or [B,1,H,W]")
    if not hr.is_floating_point() or hr.is_complex():
        raise ValueError("hr must contain real floating-point values")
    if hr.shape[-3] != 1 or any(size <= 0 for size in hr.shape):
        raise ValueError("hr must be nonempty with exactly one grayscale channel")
    if not torch.isfinite(hr).all().item():
        raise ValueError("hr contains NaN or infinite values")
    if isinstance(scale, bool) or not isinstance(scale, Real):
        raise ValueError("scale must be a real scalar")
    scale = float(scale)
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("scale must be finite and >=1")
    if mode not in {"bicubic", "fourier_magnitude"}:
        raise ValueError("mode must be 'bicubic' or 'fourier_magnitude'")
    height, width = hr.shape[-2:]
    low_height, low_width = round(height / scale), round(width / scale)
    if min(low_height, low_width) < 1 or low_height > height or low_width > width:
        raise ValueError(f"scale={scale} gives invalid LR size {(low_height, low_width)} "
                         f"for HR size {(height, width)}")
    image = hr.unsqueeze(0) if hr.ndim == 3 else hr
    work = image.float() if image.dtype in (torch.float16, torch.bfloat16) else image
    if mode == "bicubic":
        lr = F.interpolate(work, size=(low_height, low_width), mode="bicubic",
                           align_corners=False, antialias=True)
    else:
        spectrum = torch.fft.fftshift(torch.fft.fft2(work, norm="forward"), dim=(-2, -1))
        top, left = height // 2 - low_height // 2, width // 2 - low_width // 2
        cropped = spectrum[..., top:top + low_height, left:left + low_width]
        lr = torch.fft.ifft2(torch.fft.ifftshift(cropped, dim=(-2, -1)), norm="forward").abs()
    lr = lr.to(dtype=hr.dtype)
    if hr.ndim == 3:
        lr = lr.squeeze(0)
    return lr, (height / low_height, width / low_width)


def validate_condition_mode(mode):
    if mode not in {"center", "three-frame"}:
        raise ValueError("condition_mode must be center or three-frame")


def window_indices(frames, mode):
    """Sequence boundaries, never minibatch boundaries; non-cyclic replication."""
    validate_condition_mode(mode)
    if frames < 1:
        raise ValueError("cine must contain at least one frame")
    center = np.arange(frames)
    offsets = np.array([0, 0, 0] if mode == "center" else [-1, 0, 1])
    return np.clip(center[:, None] + offsets, 0, frames - 1)


def cine_windows(lr_center, mode):
    if lr_center.ndim != 4 or lr_center.shape[1] != 1:
        raise ValueError("lr_center must be [T,1,h,w]")
    indices = torch.as_tensor(window_indices(len(lr_center), mode), device=lr_center.device)
    return lr_center[indices, 0]


def degrade_window(hr_window, scale, mode):
    if hr_window.ndim != 4 or hr_window.shape[1] != 3:
        raise ValueError("hr_window must be [B,3,H,W]")
    batch, _, height, width = hr_window.shape
    lr, effective = make_lr(hr_window.reshape(batch * 3, 1, height, width), scale, mode)
    lr_window = lr.reshape(batch, 3, *lr.shape[-2:])
    return lr_window[:, 1:2], lr_window, effective
