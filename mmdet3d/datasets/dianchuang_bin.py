"""Dianchuang 704x256 RGB ``.bin`` layout and decode.

Dump folders encode the collection date in the name (``0905``, ``0903_0``,
``0908_100456``). 0902–0905 are HWC interleaved RGB; 0907 and later are CHW
planar RGB (R plane, then G, then B). Bins are never rewritten; callers pick
the layout from that date cutoff.

Path examples::

    /data1/ziyi/dianchuang_data/0905/20260902_101121/sub_0001/1015.image0.bin
    /data1/ziyi/dianchuang_data/0908_100456/sub_0001/1015.image0.bin
"""
from __future__ import annotations

import os
import re

import numpy as np

IMG_W, IMG_H = 704, 256
RGB_SIZE = IMG_W * IMG_H * 3
# MMDD >= this -> CHW planar. 0902–0905 dumps are HWC; 0907+ are CHW.
CHW_FROM_MMDD = 907
_DUMP_MMDD = re.compile(r'(?:^|/)(09[0-9]{2})(?:[_/]|$)')
_layout_cache = {}


def dump_mmdd_from_path(path):
    """Return dump MMDD as int (e.g. 905, 908) or None if not in the path."""
    text = os.path.normpath(str(path)).replace('\\', '/')
    m = _DUMP_MMDD.search('/' + text)
    if not m:
        return None
    return int(m.group(1))


def bin_layout_from_path(path):
    """``'hwc'`` or ``'chw'`` from the dump date in ``path``.

    Unknown / date-less paths default to CHW (current car dump format).
    Cached per parent directory so a clip is classified once.
    """
    key = os.path.dirname(os.path.abspath(path))
    layout = _layout_cache.get(key)
    if layout is not None:
        return layout
    mmdd = dump_mmdd_from_path(path)
    if mmdd is None:
        layout = 'chw'
    else:
        layout = 'chw' if mmdd >= CHW_FROM_MMDD else 'hwc'
    _layout_cache[key] = layout
    return layout


def is_dianchuang_bin(path):
    name = str(path).lower()
    return name.endswith('image0.bin') or name.endswith('image1.bin')


def read_dianchuang_bin_bgr(path, layout=None):
    """Load a 704x256 RGB bin and return HWC BGR uint8 (OpenCV order)."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != RGB_SIZE:
        raise ValueError('bad dianchuang bin size %s: got %d want %d' % (
            path, raw.size, RGB_SIZE))
    if layout is None:
        layout = bin_layout_from_path(path)
    if layout == 'chw':
        rgb = raw.reshape(3, IMG_H, IMG_W).transpose(1, 2, 0)
    elif layout == 'hwc':
        rgb = raw.reshape(IMG_H, IMG_W, 3)
    else:
        raise ValueError('unknown bin layout %r for %s' % (layout, path))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def try_read_dianchuang_bin_bgr(path, layout=None):
    """Like ``read_dianchuang_bin_bgr`` but returns None on missing/bad size."""
    if not os.path.isfile(path):
        return None
    try:
        return read_dianchuang_bin_bgr(path, layout=layout)
    except ValueError:
        return None
