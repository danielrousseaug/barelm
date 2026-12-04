"""Checks that two GGUF files hold the same tensors, byte for byte.

    python scripts/compare_gguf.py A.gguf B.gguf
"""
import sys

from gguf import GGUFReader

a, b = ({t.name: t for t in GGUFReader(p).tensors} for p in sys.argv[1:3])


def shape(t):
    """llama-quantize writes trailing dimensions of 1; they mean nothing."""
    dims = [int(d) for d in t.shape]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return dims


if a.keys() != b.keys():
    sys.exit("different tensor names")
for name, t in a.items():
    if t.tensor_type != b[name].tensor_type or shape(t) != shape(b[name]):
        sys.exit(f"{name}: different type or shape")
    if t.data.tobytes() != b[name].data.tobytes():
        sys.exit(f"{name}: different data")
print(f"{len(a)} tensors identical")
