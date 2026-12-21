"""Compare the Android SCRFD settings on a host CPU. Supply a local det_500m.onnx."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
from PIL import Image


def session(model, level):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = level
    options.log_severity_level = 3  # Exported SCRFD declares square output dimensions.
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def benchmark(model):
    levels = ort.GraphOptimizationLevel
    basic = session(model, levels.ORT_ENABLE_BASIC)
    full = session(model, levels.ORT_ENABLE_ALL)
    sample = Path(__file__).parent / "app/src/main/assets/kirks/kirk_0.jpg"
    with Image.open(sample) as image:
        target = image.convert("RGB").crop((0, 250, 768, 682))

    print(f"ONNX Runtime {ort.__version__}, CPU, 2 threads, 60 timed runs per setting")
    for w, h in [(480, 480), (480, 288), (320, 320), (320, 192)]:
        canvas = Image.new("RGB", (w, h))
        canvas.paste(target.resize((w, w * 9 // 16)))
        chw = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)
        data = {basic.get_inputs()[0].name: np.ascontiguousarray((chw[None] - 127.5) / 128)}
        old = basic.run(None, data)
        new = full.run(None, data)
        for i, stride in enumerate((8, 16, 32)):
            anchors = (h // stride) * (w // stride) * 2
            for j, cols in enumerate((1, 4, 10)):
                index = i + j * 3
                assert new[index].shape == (anchors, cols)
                assert np.isfinite(new[index]).all()
                np.testing.assert_allclose(new[index], old[index], atol=2e-4, rtol=2e-4)

        timings = {basic: [], full: []}
        for step in range(66):
            for runner in ((basic, full) if step % 2 == 0 else (full, basic)):
                start = perf_counter_ns()
                runner.run(None, data)
                elapsed = (perf_counter_ns() - start) / 1e6
                if step >= 6:
                    timings[runner].append(elapsed)
        print(f"{w}x{h} median ms: BASIC {median(timings[basic]):.2f}, ALL {median(timings[full]):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    benchmark(parser.parse_args().model)
