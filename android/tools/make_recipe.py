"""Generate byte ranges from the original ONNX and convert_swap.py output.

The Android converter needs only metadata changes and offsets into a verified
input file. Offsets refer to serialized protobuf bytes, not in-memory tensors.
"""
import argparse
import difflib
import hashlib
import mmap


def varint(data, pos):
    value = 0
    for i in range(10):
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << (7 * i)
        if byte < 128:
            return value, pos
    raise ValueError("Invalid varint")


def fields(data, pos, end):
    while pos < end:
        key, pos = varint(data, pos)
        wire = key & 7
        start = pos
        if wire == 0:
            _, pos = varint(data, pos)
        elif wire == 1:
            pos += 8
        elif wire == 5:
            pos += 4
        elif wire == 2:
            size, start = varint(data, pos)
            pos = start + size
        else:
            raise ValueError(wire)
        yield key >> 3, start, pos
    if pos != end:
        raise ValueError("Unexpected end of protobuf")


def tensors(data):
    graph = next(t for t in fields(data, 0, len(data)) if t[0] == 7)
    for tag, start, end in fields(data, *graph[1:]):
        if tag != 5:  # GraphProto.initializer
            continue
        t = {k: (a, b) for k, a, b in fields(data, start, end)}
        name = data[slice(*t[8])]
        dtype = varint(data, t[2][0])[0]
        if 9 in t:  # TensorProto.raw_data
            yield name, dtype, *t[9]


def opened(path, digest):
    with open(path, "rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected model in {path}")
    return data


def metadata(src, dst, x, y, i, j):
    start = x
    while y > x and j > i and src[x] == dst[i]:
        x += 1
        i += 1
    if x > start:
        print("copy", start, x - start)
    # Large identical regions such as the unused projection matrix were copied above.
    if max(y - x, j - i) >= 65536:
        raise ValueError("Unexpected metadata size")
    previous = 0
    matcher = difflib.SequenceMatcher(None, src[x:y], dst[i:j], autojunk=False)
    for u, v, n in matcher.get_matching_blocks():
        if n < 6 and v < j - i:
            continue
        if v > previous:
            print("literal", dst[i+previous:i+v].hex())
        if n:
            print("copy", x + u, n)
        previous = v + n


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original")
    cli.add_argument("converted")
    args = cli.parse_args()
    src = opened(args.original, "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af")
    dst = opened(args.converted, "a53bb735e0659231a04eaae736bcf310ae3e474f70d4ab9235199641e89be826")
    x = i = 0
    for left, right in zip(tensors(src), tensors(dst), strict=True):
        name, dtype, y, end = left
        other, target_type, j, stop = right
        assert name == other
        metadata(src, dst, x, y, i, j)
        if end > y:
            if dtype == target_type:
                assert src[y:end] == dst[j:stop]
                print("copy", y, end - y)
            else:
                assert dtype == 1 and target_type == 10 and end - y == 2 * (stop - j)
                print("half", y, end - y)
        x, i = end, stop
    metadata(src, dst, x, len(src), i, len(dst))
