"""Generate an optional, local WebGPU candidate. Never overwrite the FP32 reference.

Keep Conv/Gemm weights and main feature maps in FP16 while keeping the 12 AdaIN
InstanceNorm subgraphs (where (x - mean)^2 reaches ~1.86e6 > FP16 max 65504)
and final output scaling in FP32.
"""
from pathlib import Path
import argparse
import hashlib
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fp32_block_list(model):
    nodes = list(model.graph.node)
    blocked = []
    # 12 AdaIN InstanceNorm chains: ReduceMean -> Sub -> Mul(sq) -> ReduceMean -> Add(eps) -> Sqrt -> Div -> Mul
    for i, node in enumerate(nodes):
        if node.op_type == 'ReduceMean' and i + 7 < len(nodes):
            chain = nodes[i:i + 8]
            if [c.op_type for c in chain] == ['ReduceMean', 'Sub', 'Mul', 'ReduceMean', 'Add', 'Sqrt', 'Div', 'Mul']:
                blocked.extend(c.name for c in chain)
    if len(blocked) != 96:
        raise ValueError(f"Expected 96 AdaIN norm nodes, found {len(blocked)}")
    # Keep final Tanh -> Add -> Div in FP32 straight to the FP32 graph output
    tail = nodes[-3:]
    if [n.op_type for n in tail] != ['Tanh', 'Add', 'Div']:
        raise ValueError(f"Unexpected tail ops: {[n.op_type for n in tail]}")
    blocked.extend(n.name for n in tail)
    return blocked


def cast_target(node):
    if node.op_type != 'Cast':
        return None
    for attr in node.attribute:
        if attr.name == 'to':
            return attr.i
    return None


def collapse_roundtrip_casts(model):
    """Remove redundant Cast(FP32->FP16) -> Cast(FP16->FP32) between adjacent FP32 nodes."""
    graph_outputs = {o.name for o in model.graph.output}
    while True:
        consumers = {}
        for node in model.graph.node:
            for inp in node.input:
                consumers.setdefault(inp, []).append(node)
        remove_ids = set()
        rewire = {}
        for node in model.graph.node:
            if cast_target(node) != onnx.TensorProto.FLOAT16:
                continue
            out = node.output[0]
            if out in graph_outputs:
                continue
            cons = consumers.get(out, [])
            if cons and all(cast_target(c) == onnx.TensorProto.FLOAT for c in cons):
                src = node.input[0]
                remove_ids.add(id(node))
                for c in cons:
                    remove_ids.add(id(c))
                    if c.output[0] in graph_outputs:
                        rewire[src] = c.output[0]
                    else:
                        rewire[c.output[0]] = src
        if not remove_ids:
            break
        kept = [n for n in model.graph.node if id(n) not in remove_ids]
        for node in kept:
            for idx, inp in enumerate(node.input):
                if inp in rewire:
                    node.input[idx] = rewire[inp]
            for idx, out in enumerate(node.output):
                if out in rewire:
                    node.output[idx] = rewire[out]
        del model.graph.node[:]
        model.graph.node.extend(kept)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("original", type=Path)
parser.add_argument("destination", type=Path)
args = parser.parse_args()
if digest(args.original) != "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af":
    parser.error("Expected the original FP32 INSwapper 128 file")
if args.destination.exists():
    parser.error("Choose a new file")
orig = onnx.load(args.original)
m = convert_float_to_float16(
    orig,
    keep_io_types=True,
    disable_shape_infer=True,
    node_block_list=fp32_block_list(orig),
)
collapse_roundtrip_casts(m)
del m.graph.value_info[:]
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
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, args.destination)
print(digest(args.destination))
