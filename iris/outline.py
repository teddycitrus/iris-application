"""Outlines on top of all windows that clicks and the search for buttons pass straight through."""

import ctypes
import threading
from ctypes import wintypes

from .desktop import gdi32, kernel32, user32

MARGIN = 8
CLEAR, SHADOW, ACCENT, OTHER = 0xFF00FF, 0x201C19, 0xFFB35F, 0xC8BDB0      # 0xBBGGRR; the first is see-through
EX_STYLE = 0x00080000 | 0x00000020 | 0x00000008 | 0x00000080 | 0x08000000     # layered, click-through, topmost, tool, no focus
POPUP, COLOR_KEY, NO_ACTIVATE, HIDE, HOLLOW = 0x80000000, 1, 0x0010 | 0x0040, 0, 5
WM_PAINT, WM_CLOSE, WM_DESTROY, WM_CHANGE = 0x000F, 0x0010, 0x0002, 0x8001

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _Class(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("proc", WNDPROC), ("extra", ctypes.c_int), ("more", ctypes.c_int),
                ("instance", wintypes.HINSTANCE), ("icon", wintypes.HICON), ("cursor", wintypes.HANDLE),
                ("brush", wintypes.HBRUSH), ("menu", wintypes.LPCWSTR), ("name", wintypes.LPCWSTR)]


class _Paint(ctypes.Structure):
    _fields_ = [("dc", wintypes.HDC), ("erase", wintypes.BOOL), ("rect", wintypes.RECT), ("restore", wintypes.BOOL),
                ("update", wintypes.BOOL), ("reserved", ctypes.c_byte * 32)]


user32.DefWindowProcW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
user32.DefWindowProcW.restype = LRESULT
user32.CreateWindowExW.argtypes = (wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                   wintypes.HINSTANCE, wintypes.LPVOID)
user32.CreateWindowExW.restype = wintypes.HWND
user32.SetWindowPos.argtypes = (wintypes.HWND, wintypes.HWND) + (ctypes.c_int,) * 4 + (wintypes.UINT,)
user32.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
user32.SetLayeredWindowAttributes.argtypes = (wintypes.HWND, wintypes.DWORD, ctypes.c_ubyte, wintypes.DWORD)
user32.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
user32.InvalidateRect.argtypes = (wintypes.HWND, wintypes.LPVOID, wintypes.BOOL)
user32.BeginPaint.argtypes = user32.EndPaint.argtypes = (wintypes.HWND, ctypes.POINTER(_Paint))
user32.BeginPaint.restype = wintypes.HDC
user32.FillRect.argtypes = (wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.HBRUSH)
user32.DestroyWindow.argtypes = (wintypes.HWND,)
gdi32.CreateSolidBrush.restype = gdi32.CreatePen.restype = gdi32.GetStockObject.restype = wintypes.HGDIOBJ
gdi32.SelectObject.argtypes, gdi32.SelectObject.restype = (wintypes.HDC, wintypes.HGDIOBJ), wintypes.HGDIOBJ
gdi32.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
gdi32.RoundRect.argtypes = (wintypes.HDC,) + (ctypes.c_int,) * 6
kernel32.GetModuleHandleW.argtypes, kernel32.GetModuleHandleW.restype = (wintypes.LPCWSTR,), wintypes.HMODULE


class Outline:
    """One window around all outlined items. It is drawn only when something changes."""

    def __init__(self):
        self._want = self._shown = None         # (rects, index of the selected one)
        self._origin = 0, 0
        self._window = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="outline", daemon=True)

    def start(self):
        self._thread.start()
        self._ready.wait(2.0)
        return self

    def show(self, rects, selected):
        self._set((tuple(rects), selected))

    def hide(self):
        self._set(None)

    def stop(self):
        if self._window:
            user32.PostMessageW(self._window, WM_CLOSE, 0, 0)
        self._thread.join(timeout=1.0)

    def _set(self, want):
        if want != self._want and self._window:
            self._want = want
            user32.PostMessageW(self._window, WM_CHANGE, 0, 0)

    def _run(self):
        self._proc = WNDPROC(self._message)             # kept, or it is freed while Windows still calls it
        instance = kernel32.GetModuleHandleW(None)
        name = f"IrisOutline{id(self)}"
        user32.RegisterClassW(ctypes.byref(_Class(proc=self._proc, instance=instance, name=name)))
        self._window = user32.CreateWindowExW(EX_STYLE, name, "Iris", POPUP, 0, 0, 1, 1, None, None, instance, None)
        user32.SetLayeredWindowAttributes(self._window, CLEAR, 0, COLOR_KEY)
        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.DispatchMessageW(ctypes.byref(msg))
        self._window = None

    def _message(self, window, message, a, b):
        if message == WM_CHANGE:
            self._shown = self._want
            if self._shown is None:
                user32.ShowWindow(window, HIDE)
            else:
                rects = self._shown[0]
                left, top = (min(r[i] for r in rects) - MARGIN for i in (0, 1))
                right, bottom = (max(r[i] for r in rects) + MARGIN for i in (2, 3))
                self._origin = left, top
                user32.SetWindowPos(window, wintypes.HWND(-1), left, top, right - left, bottom - top, NO_ACTIVATE)
                user32.InvalidateRect(window, None, False)
            return 0
        if message == WM_PAINT:
            self._draw(window)
            return 0
        if message == WM_CLOSE:
            user32.DestroyWindow(window)
            return 0
        if message == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(window, message, a, b)

    def _draw(self, window):
        paint = _Paint()
        dc = user32.BeginPaint(window, ctypes.byref(paint))
        clear = gdi32.CreateSolidBrush(CLEAR)
        user32.FillRect(dc, ctypes.byref(paint.rect), clear)
        gdi32.DeleteObject(clear)
        if self._shown:
            rects, selected = self._shown
            gdi32.SelectObject(dc, gdi32.GetStockObject(HOLLOW))
            for i in sorted(range(len(rects)), key=lambda i: i == selected):        # the selected one on top
                inner, outer = (4, 8) if i == selected else (2, 4)
                for width, color in ((outer, SHADOW), (inner, ACCENT if i == selected else OTHER)):
                    pen = gdi32.CreatePen(0, width, color)
                    old = gdi32.SelectObject(dc, pen)
                    x, y = self._origin
                    gdi32.RoundRect(dc, rects[i][0] - x - 2, rects[i][1] - y - 2, rects[i][2] - x + 3, rects[i][3] - y + 3, 10, 10)
                    gdi32.SelectObject(dc, old)
                    gdi32.DeleteObject(pen)
        user32.EndPaint(window, ctypes.byref(paint))
