"""Fetches the gaze network once and rebuilds it as an OpenVINO model.

The network is the gaze encoder of FAZE (Park et al., ICCV 2019). Its weights are
published by ETH Zurich under the NVIDIA Source Code License, which allows
research and evaluation use only, so they are downloaded from the authors and
never stored in this repository.
"""

import collections
import hashlib
import io
import os
import pickle
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

URL = "https://files.ait.ethz.ch/projects/faze/demo_weights.zip"
SHA256 = "400620ce5da8e0075994a229d7c4518d1ade0457c1922879ae3046c4cf8fe598"
MEMBER = "demo_weights/weights_ted.pth.tar"
VERSION = 2
HEAD = Path(__file__).parent / "models" / "gaze_head.npz"


def data_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    path = Path(base) / "iris"
    path.mkdir(parents=True, exist_ok=True)
    return path


class _Unpickler(pickle.Unpickler):
    """Reads tensors from a legacy PyTorch file; anything else in the file is refused."""

    TYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}

    def __init__(self, file, storages):
        super().__init__(file)
        self.storages = storages

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, size, stride, *_: (storage, offset, size, stride)
        if module == "torch" and name in self.TYPES:
            return self.TYPES[name]
        raise pickle.UnpicklingError(f"unexpected object {module}.{name} in the weights file")

    def persistent_load(self, pid):
        _, dtype, key, _, count = pid[:5]
        self.storages[key] = (dtype, count)
        return key


def read_checkpoint(blob):
    f = io.BytesIO(blob)
    storages = {}
    for _ in range(3):      # magic number, protocol version, system info
        _Unpickler(f, {}).load()
    tensors = _Unpickler(f, storages).load()
    data = {}
    for key in _Unpickler(f, {}).load():
        dtype, count = storages[key]
        if int.from_bytes(f.read(8), "little") != count:
            raise ValueError("weights file is damaged")
        data[key] = np.frombuffer(f.read(count * np.dtype(dtype).itemsize), dtype)
    out = {}
    for name, (key, offset, size, stride) in tensors.items():
        a = np.lib.stride_tricks.as_strided(
            data[key][offset:], size, [s * data[key].itemsize for s in stride])
        out[name.removeprefix("module.")] = np.ascontiguousarray(a, np.float32)
    return out


def build(w, head=None):
    """RGB strip (uint8, 1x64x256x3) -> unit gaze vector (1x3) in the strip's own frame.

    The strip and its mirror image are both evaluated and averaged. `head` is a small
    correction trained on MPIIFaceGaze that reads the same embedding.
    """
    import openvino as ov
    from openvino import opset13 as op

    def conv(x, name, stride=1):
        k = w[name + ".weight"]
        pad = k.shape[-1] // 2
        return op.convolution(x, op.constant(k), [stride] * 2, [pad] * 2, [pad] * 2, [1, 1])

    def norm_act(x):
        x = op.mvn(x, op.constant(np.array([2, 3])), True, 1e-5, "inside_sqrt")
        return op.prelu(x, op.constant(np.float32(0.01)))

    def dense(x, name):
        return op.add(op.matmul(x, op.constant(w[name + ".weight"]), False, True),
                      op.constant(w[name + ".bias"]))

    def unit(x, axis):
        n = op.sqrt(op.reduce_sum(op.multiply(x, x), op.constant(axis), True))
        return op.divide(x, op.maximum(n, op.constant(np.float32(1e-9))))

    image = op.parameter([1, 64, 256, 3], np.uint8, name="strip")
    x = op.transpose(op.convert(image, np.float32), op.constant([0, 3, 1, 2]))
    x = op.subtract(op.multiply(x, op.constant(np.float32(2 / 255))), op.constant(np.float32(1)))
    x = op.concat([x, op.gather(x, op.constant(np.arange(256)[::-1].copy()), op.constant(3))], 0)
    x = conv(norm_act(conv(x, "encoder.initial.conv1", 2)), "encoder.initial.conv2", 2)
    for b in range(1, 5):
        for layer in range(1, 5):
            x = op.concat([x, conv(norm_act(x), f"encoder.block{b}.compo{layer}.conv")], 1)
        if b < 4:
            x = conv(norm_act(x), f"encoder.trans{b}.composite.conv")
            x = op.avg_pool(x, [2, 2], [0, 0], [0, 0], [2, 2], True)
    pooled = op.reduce_mean(x, op.constant([2, 3]), False)
    z = dense(pooled, "fc_enc")
    code = op.gather(z, op.constant(np.arange(64, 70)), op.constant(1))     # after 64 appearance values
    code = op.reshape(unit(op.reshape(code, op.constant([2, 2, 3]), False), 1), op.constant([2, 6]), False)
    gaze = unit(dense(op.relu(dense(code, "gaze1")), "gaze2"), 1)
    mirror = op.constant(np.array([[1, 1, 1], [-1, 1, 1]], np.float32))
    gaze = unit(op.reduce_sum(op.multiply(gaze, mirror), op.constant(0), True), 1)
    if head is not None:        # small turns to the right and down, in radians
        h = op.gelu(op.add(op.matmul(op.reshape(pooled, op.constant([1, -1]), False),
                                     op.constant(head["w1"].astype(np.float32)), False, True),
                           op.constant(head["b1"])), "erf")
        turn = op.add(op.matmul(h, op.constant(head["w2"]), False, True), op.constant(head["b2"]))
        yaw, pitch = (op.gather(turn, op.constant([i]), op.constant(1)) for i in (0, 1))
        gx, gy, gz = (op.gather(gaze, op.constant([i]), op.constant(1)) for i in range(3))
        flat = op.sqrt(op.add(op.multiply(gx, gx), op.multiply(gz, gz)))
        yaw = op.add(op.atan(op.divide(gx, gz)), op.multiply(yaw, op.constant(np.float32(-1))))
        pitch = op.subtract(op.atan(op.divide(gy, flat)), pitch)
        gaze = op.concat([op.multiply(op.sin(yaw), op.cos(pitch)), op.sin(pitch),
                          op.multiply(op.cos(yaw), op.cos(pitch))], 1)
    return ov.Model([op.result(gaze, name="gaze")], [image], "gaze")


def gaze_model(progress=print):
    """Path of the converted network, downloading and converting it on first use."""
    path = data_dir() / f"gaze_v{VERSION}.xml"
    if path.exists() and path.with_suffix(".bin").exists():
        return path
    import openvino as ov
    progress("Downloading the gaze network (25 MB, first run only)...")
    try:
        with urllib.request.urlopen(URL, timeout=60) as r:
            blob = r.read()
    except OSError as e:
        raise RuntimeError(f"the gaze network could not be downloaded, check the internet connection ({e})") from e
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise RuntimeError("the gaze network download does not match its checksum")
    weights = read_checkpoint(zipfile.ZipFile(io.BytesIO(blob)).read(MEMBER))
    part = path.with_name("part.xml")
    ov.save_model(build(weights, np.load(HEAD)), str(part), compress_to_fp16=True)
    part.with_suffix(".bin").replace(path.with_suffix(".bin"))
    part.replace(path)      # last, so a half-written model is never found
    progress(f"Saved {path}")
    return path


def forget():
    """Remove the converted network, so that the next call fetches it again."""
    for path in data_dir().glob("gaze_v*"):
        path.unlink(missing_ok=True)
