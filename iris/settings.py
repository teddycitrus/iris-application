"""The user's choices, kept in settings.json next to the calibration and safe to edit by hand."""

import json

from .runtime import data_dir

GESTURES = {"double blink": "blink-2", "triple blink": "blink-3", "four blinks": "blink-4",
            "long blink": "long", "left wink": "wink-left", "none": None}
ACTIONS = ("left_click", "right_click", "drag", "alt_tab")
DEFAULTS = {"left_click": "double blink", "right_click": "triple blink", "drag": "four blinks", "alt_tab": "left wink",
            "pick_buttons": True, "seconds_per_button": 1.25, "rounds": 3}


def load(path=None, log=print):
    """Settings with every value checked. A file with the defaults is written the first time."""
    path = path or data_dir() / "settings.json"
    chosen = dict(DEFAULTS)
    if not path.exists():
        path.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")
        return chosen
    try:
        read = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(read, dict):
            raise ValueError("expected { ... }")
    except (OSError, ValueError) as e:
        log(f"Cannot read {path}: {e}. Using the defaults")
        return chosen
    good = {**{a: lambda v: isinstance(v, str) and v in GESTURES for a in ACTIONS},
            "pick_buttons": lambda v: isinstance(v, bool),
            "seconds_per_button": lambda v: type(v) in (int, float) and 0.5 <= v <= 5,
            "rounds": lambda v: type(v) is int and 1 <= v <= 20}
    for key, value in read.items():
        if key not in good:
            log(f"Unknown setting {key}")
        elif good[key](value):
            chosen[key] = value
        else:
            log(f"Setting {key} cannot be {value!r}. Using {DEFAULTS[key]!r}")
    return chosen


def bindings(chosen, log=print):
    """Which action each gesture triggers. A gesture given to two actions keeps the first."""
    out = {}
    for action in ACTIONS:
        event = GESTURES[chosen[action]]
        if event in out:
            log(f"{chosen[action]} is already used for {out[event]}; {action} is off")
        elif event:
            out[event] = action
    return out
