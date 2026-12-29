"""Thin OpenVINO wrapper: picks the most efficient device and keeps one request per model."""

import os
import sys

sys.modules.setdefault("openvino_telemetry", None)      # Iris reports nothing to anyone

import openvino as ov

_core = None


def core():
    global _core
    if _core is None:
        _core = ov.Core()
        cache = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~/.cache")), "iris", "cache")
        _core.set_property({"CACHE_DIR": cache})
    return _core


class Net:
    def __init__(self, compiled, device):
        self.device = device
        self._request = compiled.create_infer_request()

    def __call__(self, *inputs):
        out = self._request.infer(list(inputs), share_inputs=True)
        return [out[k] for k in out]


def load(path, device="AUTO"):
    """Compile for the device that costs the least CPU time: NPU, then GPU, then CPU."""
    model = core().read_model(str(path))
    dynamic = {i: [1] + [d.get_length() for d in list(i.partial_shape)[1:]]
               for i in model.inputs if i.partial_shape.is_dynamic}
    if dynamic:
        model.reshape(dynamic)
    error = None
    for name in ["NPU", "GPU", "CPU"] if device == "AUTO" else [device]:
        config = {"PERFORMANCE_HINT": "LATENCY"}
        if name == "CPU":
            config["INFERENCE_NUM_THREADS"] = 2
        try:        # asking which devices exist would load every plugin, so just try
            return Net(core().compile_model(model, name, config), name)
        except RuntimeError as e:
            error = e
    raise RuntimeError(f"cannot run {path}: {error}")
