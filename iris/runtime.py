"""Where files live, and a thin OpenVINO wrapper that picks the most efficient device."""

import os
import sys
from pathlib import Path

sys.modules.setdefault("openvino_telemetry", None)      # Iris reports nothing to anyone

import openvino as ov

MODELS = Path(__file__).parent / "models"
_core = None


def data_dir():
    """Folder for the calibration, the log and compiled models."""
    path = Path(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")) / "iris"
    path.mkdir(parents=True, exist_ok=True)
    return path


def core():
    global _core
    if _core is None:
        _core = ov.Core()
        _core.set_property({"CACHE_DIR": str(data_dir() / "cache")})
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
