"""Generate an optional, local WebGPU candidate. Never overwrite the FP32 reference."""
from pathlib import Path
import argparse
import hashlib
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("original", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
if digest(args.original) != "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af":
    parser.error("Expected the original FP32 INSwapper 128 file")
if args.destination.exists():
    parser.error("Choose a new file")
m = convert_float_to_float16(onnx.load(args.original), keep_io_types=True, disable_shape_infer=True)
# Put Cast nodes inserted at the graph boundary into topological order.
known = {t.name for t in m.graph.input} | {t.name for t in m.graph.initializer} | {''}
todo = list(m.graph.node)
ordered = []
while todo:
    remaining = []
    for node in todo:
        if all(name in known for name in node.input):
            ordered.append(node)
            known.update(node.output)
        else:
            remaining.append(node)
    if len(todo) == len(remaining):
        raise ValueError("Unresolved dependencies")
    todo = remaining
del m.graph.node[:]
m.graph.node.extend(ordered)
onnx.checker.check_model(m)
onnx.save(m, args.destination)
print(digest(args.destination))
