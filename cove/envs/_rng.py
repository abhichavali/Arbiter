"""Per-env PCG64 generators whose full state round-trips through a uint64 array."""
from __future__ import annotations

import numpy as np

_M64 = (1 << 64) - 1


def rng_to_array(g: np.random.Generator) -> np.ndarray:
    st = g.bit_generator.state
    if st["bit_generator"] != "PCG64":
        raise TypeError(st["bit_generator"])
    s, inc = st["state"]["state"], st["state"]["inc"]
    return np.array([s >> 64, s & _M64, inc >> 64, inc & _M64, st["has_uint32"], st["uinteger"]], dtype=np.uint64)


def rng_from_array(a: np.ndarray) -> np.random.Generator:
    a = [int(x) for x in np.asarray(a, dtype=np.uint64)]
    g = np.random.Generator(np.random.PCG64())
    g.bit_generator.state = {
        "bit_generator": "PCG64",
        "state": {"state": (a[0] << 64) | a[1], "inc": (a[2] << 64) | a[3]},
        "has_uint32": a[4], "uinteger": a[5],
    }
    return g
