"""Windows input and screen facts through user32, with no third-party packages."""

import ctypes
import threading
import time
import winsound
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32")
kernel32 = ctypes.WinDLL("kernel32")

ULONG_PTR = ctypes.c_size_t
LEFT, RIGHT = (0x0002, 0x0004), (0x0008, 0x0010)
WHEEL = 0x0800
KEY_UP = 0x0002
VK_MENU, VK_TAB, VK_LBUTTON = 0x12, 0x09, 0x01
MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x0001, 0x0002, 0x4000
WM_HOTKEY, WM_QUIT = 0x0312, 0x0012


class _Mouse(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ULONG_PTR)]


class _Key(ctypes.Structure):
    _fields_ = [("vk", wintypes.WORD), ("scan", wintypes.WORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("extra", ULONG_PTR)]


class _Union(ctypes.Union):
    _fields_ = [("mouse", _Mouse), ("key", _Key)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _Union)]


user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int)


def be_dpi_aware():
    """Work in real pixels. Must run before any window is created."""
    if not user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
        user32.SetProcessDPIAware()


class _Throttling(ctypes.Structure):
    _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]


def full_speed():
    """Opt out of the slowdown Windows gives programs without a window in front. Iris always is one, and
    a program started that way while the laptop was idle ran 15 times slower. True if Windows agreed."""
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    speed, timers, which = 1, 4, 4          # what is controlled, and the number of this setting
    want = _Throttling(1, speed | timers, 0)
    return bool(kernel.SetProcessInformation(kernel.GetCurrentProcess(), which, ctypes.byref(want), ctypes.sizeof(want)))


def screen_size():
    """Primary screen as ((width, height) px, (width, height) cm)."""
    px = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    dc = user32.GetDC(None)
    mm = gdi32.GetDeviceCaps(dc, 4), gdi32.GetDeviceCaps(dc, 6)
    user32.ReleaseDC(None, dc)
    if not (100 < mm[0] < 2000 and 60 < mm[1] < 1500):      # projectors and VMs report nonsense
        mm = 310, 310 * px[1] / px[0]
    return px, (mm[0] / 10, mm[1] / 10)


def cursor():
    p = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(p))
    return p.x, p.y


def move(x, y):
    user32.SetCursorPos(int(round(x)), int(round(y)))


def _send(*inputs):
    user32.SendInput(len(inputs), (_Input * len(inputs))(*inputs), ctypes.sizeof(_Input))


def _mouse(flags, data=0):
    return _Input(0, _Union(mouse=_Mouse(0, 0, data & 0xFFFFFFFF, flags, 0, 0)))


def _key(vk=0, scan=0, flags=0):
    return _Input(1, _Union(key=_Key(vk, scan, flags, 0, 0)))


def click(button=LEFT):
    _send(_mouse(button[0]), _mouse(button[1]))


def press(down, button=LEFT):
    _send(_mouse(button[0] if down else button[1]))


def scroll(amount):
    _send(_mouse(WHEEL, amount))


def alt_tab():
    _send(_key(VK_MENU), _key(VK_TAB), _key(VK_TAB, flags=KEY_UP), _key(VK_MENU, flags=KEY_UP))


def left_button_down():
    return bool(user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000)


def tone(*notes):
    """Play (frequency, ms) notes without blocking."""
    threading.Thread(target=lambda: [winsound.Beep(f, ms) for f, ms in notes], daemon=True).start()


class Hotkeys:
    """System-wide Ctrl+Alt+<letter> shortcuts. Costs nothing until one is pressed."""

    def __init__(self, actions):
        self.actions = actions
        self.failed = []
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hotkeys", daemon=True)

    def start(self):
        self._thread.start()
        self._ready.wait(2.0)
        return self

    def _run(self):
        self._id = kernel32.GetCurrentThreadId()
        letters = list(self.actions)
        for i, letter in enumerate(letters, 1):
            if not user32.RegisterHotKey(None, i, MOD_ALT | MOD_CONTROL | MOD_NOREPEAT, ord(letter)):
                self.failed.append(letter)
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                self.actions[letters[msg.wParam - 1]]()
        for i in range(1, len(letters) + 1):
            user32.UnregisterHotKey(None, i)

    def stop(self):
        user32.PostThreadMessageW(self._id, WM_QUIT, 0, 0)
        self._thread.join(timeout=1.0)
