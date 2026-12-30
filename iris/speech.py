"""Dictation through Hex, with VOSK as the offline fallback."""

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

TIMEOUT = 30            # seconds to wait for Hex to start or return a transcript
CHECK = 1.0             # seconds between looks at whether Hex is still recording
VOSK_FOLDER = Path(__file__).resolve().parent.parent / "vosk-model-en-us-0.22"
VOSK_RATE = 16000


def find_hex():
    """hex.exe from HEX_EXE, then the managed install's current version, then PATH."""
    if os.environ.get("HEX_EXE"):
        return os.environ["HEX_EXE"]
    support = Path(os.environ.get("APPDATA", "")) / "hex"
    pointer = support / "current-version"
    if pointer.exists():
        exe = support / "versions" / pointer.read_text().strip() / "hex.exe"
        if exe.exists():
            return str(exe)
    return shutil.which("hex")


class Speech:
    """start() and stop() record; finished transcripts appear in `texts`."""

    def __init__(self, backend="auto", log=print):
        self.log = log
        self.texts = queue.Queue()
        self.recording = False
        self.name = None
        self._hex = None
        self._vosk = None
        self._thread = None
        if backend in ("auto", "hex"):
            self._find_hex()
        if self.name is None and backend in ("auto", "vosk"):
            self._load_vosk()

    @property
    def available(self):
        return self.name is not None

    @property
    def busy(self):
        """Recording, or still turning the last recording into text."""
        return self.recording or (self._thread is not None and self._thread.is_alive())

    def toggle(self):
        if self.recording:
            self.recording = False
            return False
        if not self.available or self.busy:
            return None
        self.recording = True
        work = self._record_hex if self._hex else self._record_vosk
        self._thread = threading.Thread(target=work, name="speech", daemon=True)
        self._thread.start()
        return True

    def close(self):
        self.recording = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run_hex(self, *args):
        return subprocess.run([self._hex, *args], capture_output=True, text=True, encoding="utf-8",
                              timeout=TIMEOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _find_hex(self):
        self._hex = find_hex()
        if not self._hex:
            return
        try:
            # Opens Hex if needed and returns once it answers. No pipes: Hex would inherit them and
            # keep this call waiting for as long as it runs.
            started = subprocess.run([self._hex, "start"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     timeout=TIMEOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if started.returncode == 0:
                self.name = "Hex"
                return
            self.log("Hex is installed but did not start")
        except (OSError, subprocess.TimeoutExpired) as e:
            self.log(f"Hex is installed but could not be reached: {e}")
        self._hex = None

    def _load_vosk(self):
        if not VOSK_FOLDER.exists():
            return
        try:
            import sounddevice
            import vosk
        except ImportError:
            return
        self.log("Loading the VOSK model (15 to 30 seconds)...")
        vosk.SetLogLevel(-1)
        try:
            self._vosk = vosk.Model(str(VOSK_FOLDER)), vosk.KaldiRecognizer, sounddevice
            self.name = "VOSK"
        except Exception as e:      # vosk raises a bare Exception for a broken model folder
            self.log(f"VOSK could not load its model: {e}")

    def _hex_records(self):
        """Whether Hex is recording. None when it does not say."""
        try:
            return json.loads(self._run_hex("status", "--json").stdout)["capture"]["state"] == "recording"
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
            return None

    def _record_hex(self):
        try:
            if self._hex_records():
                self.log("Hex is already recording; left alone")
                return
            result = self._run_hex("dictation", "start")
            if result.returncode != 0:
                self.log(f"Hex could not start dictation: {(result.stderr or result.stdout).strip()}")
                return
            checked = time.monotonic()
            while self.recording:
                time.sleep(0.05)
                if time.monotonic() - checked > CHECK:
                    # Its own shortcut can end or cancel the recording. Waiting on would freeze the cursor.
                    if self._hex_records() is False:
                        self.log("The recording was ended in Hex")
                        return
                    checked = time.monotonic()
            # --print waits for the transcript and prints it instead of pasting; exit 4 means no speech.
            result = self._run_hex("dictation", "stop", "--print")
            text = result.stdout.strip()
            if result.returncode == 0 and text:
                self.texts.put(text)
            elif result.returncode == 4:
                self.log("Hex heard no speech")
            else:
                self.log(f"Hex dictation failed: {(result.stderr or result.stdout).strip()}")
        except (OSError, subprocess.TimeoutExpired) as e:
            self.log(f"Hex error: {e}")
        finally:
            self.recording = False

    def _record_vosk(self):
        model, recognizer_type, sounddevice = self._vosk
        try:
            recognizer = recognizer_type(model, VOSK_RATE)
            heard = []

            def on_audio(data, frames, clock, status):
                if recognizer.AcceptWaveform(bytes(data)):
                    heard.append(json.loads(recognizer.Result()).get("text", ""))

            with sounddevice.RawInputStream(samplerate=VOSK_RATE, channels=1, dtype="int16",
                                            blocksize=4000, callback=on_audio):
                while self.recording:
                    time.sleep(0.05)
            heard.append(json.loads(recognizer.FinalResult()).get("text", ""))
            text = " ".join(t.strip() for t in heard if t.strip())
            if text:
                self.texts.put(text)
        except sounddevice.PortAudioError as e:
            self.log(f"Microphone error: {e}")
        finally:
            self.recording = False
