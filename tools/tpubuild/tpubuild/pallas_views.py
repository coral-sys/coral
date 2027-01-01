"""Pallas's TPU interpret mode reads and writes memory by ranges alone and fails on a reshaped or bitcast reference ("'ReshapeTransform'
object has no attribute 'indices'"). `views()` teaches it both. Races are not looked for in this form."""
import contextlib
import functools
from unittest import mock

import jax
import numpy as np
from jax._src.pallas.mosaic.interpret import interpret_pallas_call as interpreter
from jax._src.pallas.mosaic.interpret import utils
from jax._src.state import indexing
from jax._src.state import types


def _ranges(transforms) -> bool:
    return all(isinstance(t, indexing.NDIndexer) for t in transforms)


def _cast(a: np.ndarray, dtype) -> np.ndarray:
    """A TPU bitcast: a wider word holds the neighbours in the second to last dimension, the first of them in its low bits."""
    dtype, old = np.dtype(dtype), a.dtype
    if dtype.itemsize == old.itemsize:
        return a.view(dtype)
    if (old.itemsize, dtype.itemsize) == (2, 4):
        half = a.view(np.uint16).astype(np.uint32)
        return (half[..., 0::2, :] | half[..., 1::2, :] << 16).view(dtype)
    if (old.itemsize, dtype.itemsize) == (4, 2):
        whole = a.view(np.uint32)
        halves = np.stack([whole & 0xFFFF, whole >> 16], axis=-2).astype(np.uint16)
        return halves.reshape(*a.shape[:-2], 2 * a.shape[-2], a.shape[-1]).view(dtype)
    raise NotImplementedError(f"{old} as {dtype}")


def _seen(a, transform):
    if isinstance(transform, types.BitcastTransform):
        return _cast(a, transform.dtype)
    if isinstance(transform, types.ReshapeTransform):
        return a.reshape(transform.shape)
    at = utils.to_range((transform,))
    if utils.is_range_out_of_bounds_for_shape(at, a.shape[:len(at)]):
        raise IndexError(f"{at} of {a.shape}")
    return a[at]


def _written(a, transforms, value):
    if not transforms:
        return np.asarray(value, a.dtype).reshape(a.shape)
    first, *rest = transforms
    inner = _written(_seen(a, first).copy(), rest, value)
    if isinstance(first, types.BitcastTransform):
        return _cast(inner, a.dtype)
    if isinstance(first, types.ReshapeTransform):
        return inner.reshape(a.shape)
    a = a.copy()
    a[utils.to_range((first,))] = inner
    return a


@contextlib.contextmanager
def views():
    get, store, swap = interpreter.get, interpreter.store, interpreter.swap

    @functools.wraps(get)
    def read(token, device, core, space, buffer, transforms, *args, **kwargs):
        if _ranges(transforms):
            return get.__wrapped__(token, device, core, space, buffer, transforms, *args, **kwargs)
        token, a = get.__wrapped__(token, device, core, space, buffer, (), *args, **kwargs)
        return token, functools.reduce(_seen, jax.tree.map(int, transforms), a)

    @functools.wraps(store)
    def write(token, device, core, space, buffer, transforms, value, *args, **kwargs):
        if not _ranges(transforms):
            _, a = get.__wrapped__(token, device, core, space, buffer, ())
            value, transforms = _written(a, jax.tree.map(int, transforms), np.asarray(value)), ()
        return store.__wrapped__(token, device, core, space, buffer, transforms, value, *args, **kwargs)

    @functools.wraps(swap)
    def exchange(token, device, core, space, buffer, transforms, value, mask, *args, **kwargs):
        if _ranges(transforms):
            return swap.__wrapped__(token, device, core, space, buffer, transforms, value, mask, *args, **kwargs)
        token, old = read(token, device, core, space, buffer, transforms)
        new = np.asarray(value) if mask is None else np.where(np.asarray(mask), np.asarray(value), old)
        return write(token, device, core, space, buffer, transforms, new), old

    read.__wrapped__, write.__wrapped__, exchange.__wrapped__ = read, write, exchange
    with mock.patch.object(interpreter, "get", read), mock.patch.object(interpreter, "store", write), \
            mock.patch.object(interpreter, "swap", exchange):
        yield
