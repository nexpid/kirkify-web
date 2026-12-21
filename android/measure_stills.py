"""CPU proxy, NOT Android. Three independent stills, no video I/O or saved images.
Run with the four downloaded models in DIR. See README for model names.
"""
import argparse
import collections
import json
from pathlib import Path
from time import perf_counter_ns as clock

import cv2
import numpy as np
import onnxruntime as ort

ASSETS = Path(__file__).parent / "app/src/main/assets"
NAMES = ["det_500m", "w600k_r50", "inswapper_128", "gfpgan_1.4_fp16"]
POINTS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                   [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
FFHQ = np.array([[192.98138, 239.94708], [318.90277, 240.19360], [256.63416, 314.01935],
                 [201.26117, 371.41043], [313.08905, 371.15118]], np.float32)


def model(directory, index, spin, profile=False):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    opt.add_session_config_entry("session.intra_op.allow_spinning", str(int(spin)))
    opt.enable_profiling = profile
    return ort.InferenceSession(str(directory / (NAMES[index] + ".onnx")), opt,
                                providers=["CPUExecutionProvider"])


def image(n):
    return cv2.cvtColor(cv2.imread(str(ASSETS / f"kirks/kirk_{n}.jpg")), cv2.COLOR_BGR2RGB)


def normalize(x):
    return x / np.linalg.norm(x)


def detector_input(rgb):
    h, w = rgb.shape[:2]
    nw, nh = round(w * 640 / max(w, h)), round(h * 640 / max(w, h))
    buf = np.zeros(((nh+31)//32*32, (nw+31)//32*32, 3), np.float32)
    buf[:nh, :nw] = cv2.resize(rgb, (nw, nh))
    return np.ascontiguousarray((buf.transpose(2, 0, 1)[None]-127.5)/128), [nw/w, nh/h]


def detect(det, inp, scale):
    out = det.run(None, {"input.1": inp})
    level = int(np.argmax([s.max() for s in out[:3]]))
    i = out[level].argmax()
    assert out[level].flat[i] >= 0.5
    stride = 8 << level
    y, x = divmod(i//2, inp.shape[3]//stride)
    return ((out[level+6][i].reshape(5, 2)+[x, y])*stride/scale).astype(np.float32)


def crop(rgb, src, dst, size):
    a, b = src-src.mean(0), dst-dst.mean(0)
    u, v = (a*b).sum() / (a*a).sum(), (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]).sum()/(a*a).sum()
    m = np.array([[u, -v], [v, u]])
    m = np.column_stack([m, dst.mean(0)-m@src.mean(0)])
    return cv2.warpAffine(rgb, m, (size, size), flags=cv2.INTER_LINEAR), m


def tensor(rgb, divisor, bias=0):
    return np.ascontiguousarray((rgb.transpose(2, 0, 1)[None].astype(np.float32)-bias)/divisor)


def pixels(result, scale, bias=0):
    assert np.isfinite(result).all() and result.std() > 0.001
    return np.clip(np.rint(result[0].transpose(1, 2, 0)*scale+bias), 0, 255).astype(np.uint8)


def match(s, r):
    y, x = np.indices(s.shape[:2])
    center = (x-64)**2+(y-64)**2 <= (128*.36)**2
    a, b = s[center], r[center]
    ratio = (b.std(0)/(a.std(0)+.001)).clip(.78, 1.28)
    return np.rint(.55*s+.45*((s-a.mean(0))*ratio+b.mean(0))).clip(0, 255).astype(np.uint8)


def paste(rgb, face, m):
    size = len(face)
    y, x = np.indices((size, size), np.float32)
    r = np.hypot((x+.5)/size-.5, (y+.5)/size-.5)
    t = ((.495-r)/.145).clip(0, 1)
    def warp(array):
        return cv2.warpAffine(array, m, rgb.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    alpha = warp(t*t*(3-2*t))[..., None]
    alpha[alpha <= .004] = 0
    return np.rint(rgb*(1-alpha)+warp(face.astype(np.float32))*alpha).astype(np.uint8)


def quality(a, b):
    # Local RGB SSIM, Gaussian 11x11 sigma 1.5, 8 bit. Also check the face crop separately.
    def g(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)
    x, y = a.astype(np.float32), b.astype(np.float32)
    ax, ay = g(x), g(y)
    varx, vary, cov = g(x*x)-ax*ax, g(y*y)-ay*ay, g(x*y)-ax*ay
    c1, c2 = 2.55**2, 7.65**2
    s = (2*ax*ay+c1)*(2*cov+c2)/((ax*ax+ay*ay+c1)*(varx+vary+c2))
    mse = np.mean((x-y)**2)
    return round(float(s[5:-5, 5:-5].mean()), 6), round(float(10*np.log10(65025/mse)), 3) if mse else "inf"


def run(directory, reference, mode):
    spin = mode not in ('no-spin', 'fp16', 'fp32-control')
    det, rec, swap, enh = [model(directory, i, spin) for i in range(4)]
    src = image(1)
    emb = normalize(rec.run(None, {"input.1": tensor(crop(src, detect(det, *detector_input(src)),
                                                          POINTS, 112)[0], 127.5, 127.5)})[0])
    latent = normalize(emb@np.fromfile(ASSETS/"models/inswapper_emap.bin", "<f4").reshape(512, 512))
    inputs = {"source": latent, "target": np.empty((1, 3, 128, 128), np.float32)}
    if mode != 'baseline':
        binding = swap.io_binding()
        result = np.empty_like(inputs["target"])
        for key, arr in inputs.items():
            binding.bind_cpu_input(key, arr)
        binding.bind_output('output', 'cpu', 0, np.float32, result.shape, result.ctypes.data)
    rows = []
    for step, index in enumerate([0, 0, 5, 7]):
        rgb = image(index)
        t = [clock()]
        inp = detector_input(rgb)
        t.append(clock())
        pts = detect(det, *inp)
        t.append(clock())
        target, mat = crop(rgb, pts, POINTS+[8, 0], 128)
        inputs['target'][:] = tensor(target, 255)
        t.append(clock())
        if mode == 'baseline':
            result = swap.run(None, inputs)[0]
        else:
            swap.run_with_iobinding(binding)
        t.append(clock())
        face = pixels(result, 255)
        swapped = paste(rgb, match(face, target), mat)
        t.append(clock())
        hd, m2 = crop(swapped, pts, FFHQ, 512)
        fixed = pixels(enh.run(None, {"input": tensor(hd, 127.5, 127.5)})[0], 127.5, 127.5)
        full = paste(swapped, cv2.addWeighted(fixed, .8, hd, .2, 0), m2)
        t.append(clock())
        if step == 0:
            continue
        outputs = (face, swapped, full)
        if mode in ('baseline', 'fp32-control'):
            reference[index] = outputs
        scores = [quality(a, b) for a, b in zip(reference[index], outputs)]
        print(mode, index, np.round(np.diff(t)/1e6, 3), scores, flush=True)
        assert min(s[0] for s in scores) >= .96
        rows.append(np.diff(t)/1e6)
    arr = np.array(rows)
    print(mode, "mean", arr.mean(0).round(3), "p95", arr.max(0).round(3),
          "fps (no IO) swap, HD", 1000/arr[:, :-1].sum(1).mean(), 1000/arr.sum(1).mean(), flush=True)
    return inputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--fp16", action="store_true", help="Compare the converted graph with the FP32 control")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print("ORT", ort.__version__, "OpenCV", cv2.__version__, "2 ORT threads, 1 OpenCV thread")
    print("ms: preprocess, SCRFD+points, align, swap, composite, HD incl paste; SSIM/PSNR: crop, frame, HD")
    refs = {}
    if args.fp16:
        inputs = run(args.models, refs, 'fp32-control')
        NAMES[2] = 'inswapper_fp16'
        inputs = run(args.models, refs, 'fp16')
    else:
        inputs = run(args.models, refs, 'baseline')
    if args.compare and not args.fp16:
        for mode in ['bound', 'no-spin']:
            run(args.models, refs, mode)
    prof = model(args.models, 2, True, True)
    prof.run(None, inputs)
    path = Path(prof.end_profiling())
    nodes = collections.Counter()
    for event in json.loads(path.read_text()):
        if event.get("cat") == "Node" and event.get("args", {}).get("provider"):
            nodes[event["args"]["provider"], event["args"]["op_name"]] += 1
    print("profile (executed kernels)", sum(nodes.values()), dict(nodes))
    path.unlink()
