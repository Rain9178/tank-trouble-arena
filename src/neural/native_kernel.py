"""Optional Rust kernels for FastArena's wall queries."""

import ctypes
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


_ABI = 2
_FLOAT32 = np.dtype(np.float32)
_FLOAT64 = np.dtype(np.float64)
_SIZE = ctypes.c_size_t
_POINTER = ctypes.c_void_p


def native_library_path():
    suffix = {'win32': '.dll', 'darwin': '.dylib'}.get(sys.platform, '.so')
    return Path(__file__).resolve().parents[2] / '.native' / f'tta_native_arena{suffix}'


@lru_cache(maxsize=4)
def _load_library(path):
    try:
        library = ctypes.CDLL(str(path))
        abi = library.tta_native_arena_abi
        abi.argtypes = []
        abi.restype = ctypes.c_uint32
        if abi() != _ABI:
            raise OSError(f'Native arena library at {path} has an incompatible ABI')
        for function in (library.tta_nearest_wall_f32, library.tta_nearest_wall_f64):
            function.argtypes = [_POINTER, _SIZE, _POINTER, _POINTER, _POINTER, _SIZE, _SIZE, _SIZE,
                                 ctypes.c_float, ctypes.c_uint8, ctypes.c_uint8, _POINTER, _POINTER]
            function.restype = None
        library.tta_blocked_walls.argtypes = [_POINTER, _POINTER, _POINTER, _POINTER, _SIZE, _SIZE, _POINTER]
        library.tta_blocked_walls.restype = None
    except (OSError, AttributeError) as error:
        raise OSError(f'Cannot load the native arena library at {path}. '
                      'Build it with python -B -m tools.build_native_arena.') from error
    return library


def _contiguous(values, dtype):
    return np.require(values, dtype=dtype, requirements=('C', 'A'))


def _walls(values, batch):
    walls = _contiguous(values, _FLOAT32)
    if walls.ndim != 3 or walls.shape[0] != batch or walls.shape[-1] != 4:
        raise ValueError('walls must have shape (batch, wall_count, 4)')
    return walls


class NativeArenaKernel:
    def __init__(self, path=None):
        self.path = Path(path).resolve() if path is not None else native_library_path()
        self._library = _load_library(self.path)

    def nearest_wall(self, origins, delta, walls, *, padding=0., enabled=None, return_axis=False):
        """Find the first finite wall entry along each finite segment.

        A miss has fraction infinity. An origin may be shared across a row of
        segments. Reflection axes are defined for hits only.
        """
        origins = np.asarray(origins)
        delta = np.asarray(delta)
        if delta.ndim != 3 or delta.shape[2] != 2:
            raise ValueError('delta must have shape (batch, query_count, 2)')
        batch, query_count, _ = delta.shape
        if origins.shape not in ((batch, 2), (batch, query_count, 2)):
            raise ValueError('origins must have shape (batch, 2) or match delta')
        origin_count = 1 if origins.ndim == 2 else query_count
        f32_offset = np.result_type(origins.dtype, _FLOAT32) == _FLOAT32
        f32_delta = np.result_type(delta.dtype, _FLOAT32) == _FLOAT32
        dtype = np.result_type(origins.dtype, delta.dtype, _FLOAT32)
        if dtype not in (_FLOAT32, _FLOAT64):
            raise ValueError('native wall queries require real float32 or float64 coordinates')
        origins = _contiguous(origins, dtype)
        delta = _contiguous(delta, dtype)
        walls = _walls(walls, batch)
        if enabled is not None:
            enabled = _contiguous(enabled, np.bool_)
            if enabled.shape != (batch, query_count):
                raise ValueError('enabled must have shape (batch, query_count)')

        fractions = np.empty((batch, query_count), dtype=dtype)
        axes = np.empty((batch, query_count), dtype=np.uint8) if return_axis else None
        function = self._library.tta_nearest_wall_f32 if dtype == _FLOAT32 else self._library.tta_nearest_wall_f64
        function(origins.ctypes.data, origin_count, delta.ctypes.data, walls.ctypes.data,
                 None if enabled is None else enabled.ctypes.data, batch, query_count, walls.shape[1],
                 padding, f32_offset, f32_delta, fractions.ctypes.data, None if axes is None else axes.ctypes.data)
        return (fractions, axes) if return_axis else fractions

    def blocked_walls(self, poses, cosine, sine, walls):
        """Test float32 body and turret poses against the arena walls."""
        poses = _contiguous(poses, _FLOAT32)
        cosine = _contiguous(cosine, _FLOAT32)
        sine = _contiguous(sine, _FLOAT32)
        if poses.ndim != 3 or poses.shape[1:] != (2, 2):
            raise ValueError('tank poses must have shape (batch, 2, 2)')
        batch = len(poses)
        if cosine.shape != (batch, 2) or sine.shape != cosine.shape:
            raise ValueError('tank sine and cosine must have shape (batch, 2)')
        walls = _walls(walls, batch)
        blocked = np.empty((batch, 2), dtype=np.bool_)
        self._library.tta_blocked_walls(poses.ctypes.data, cosine.ctypes.data, sine.ctypes.data,
                                        walls.ctypes.data, batch, walls.shape[1], blocked.ctypes.data)
        return blocked
