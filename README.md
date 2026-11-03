<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
<div align="center">

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License][license-shield]][license-url]

</div>

<!-- PROJECT LOGO -->
<br />
<div align="center">
  <h3 align="center">Iris</h3>
  <p align="center">
    Hands-free computer control with eye gaze, blinks, winks and voice
    <br />
    <a href="https://github.com/teddycitrus/iris-application"><strong>Explore the docs &raquo;</strong></a>
    <br />
    <br />
    <a href="https://github.com/teddycitrus/iris-application/issues/new?labels=bug">Report Bug</a>
    &middot;
    <a href="https://github.com/teddycitrus/iris-application/issues/new?labels=enhancement">Request Feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li><a href="#architecture">Architecture</a></li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#hex-recommended-for-dictation">Hex (Recommended for Dictation)</a></li>
        <li><a href="#vosk-speech-model-optional-fallback">VOSK Speech Model (Optional Fallback)</a></li>
        <li><a href="#run">Run</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#configuration">Configuration</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

Iris is a Python accessibility tool that lets you control your computer without a mouse. With a standard webcam it tracks your gaze to move the cursor, turns blinks and winks into clicks, and starts speech-to-text when you hold your mouth open, all in real time with no OpenCV window. Dictation runs through [Hex](https://anoma.ly/hex) when it is installed and falls back to VOSK. Built at Hack The Valley X at UTSC, where it won the Future Impact category and placed 4th overall.

The gaze engine fuses head pose and iris position, both divided by the inter-eye width so the signal does not change with how close you sit. A One Euro Filter smooths it (steady when you hold still, responsive when you look quickly), a magnitude clamp stops a single bad frame from flinging the cursor, and the cursor freezes while both eyes are closed so blinking to click does not move your aim.

Everything runs from a single `main.py`. The eye path is fully hands-free; hand gestures are optional extras that only act when your hands are visible.

Key capabilities:

* **Gaze cursor**: head and iris fusion with One Euro smoothing and an auto-captured neutral position
* **Blink and wink actions**: double blink to left click, triple blink to right click, left wink for Alt+Tab, right wink at the top or bottom of the screen to scroll
* **On-device dictation**: hold your mouth open for 1.5 s to start or stop recording; Hex (or VOSK as a fallback) transcribes it and the text is typed where your cursor is
* **Input locking**: every input is locked while speech is transcribed and typed, so stray blinks cannot click
* **Global hotkeys**: Ctrl+Alt+E pauses or resumes control and Ctrl+Alt+Q quits, from any window
* **Optional hand gestures**: pinch to click and drag, thumb-index gap to set cursor speed, prayer hands to pause

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

| layer | tools |
|---|---|
| language | ![Python](https://img.shields.io/badge/Python_3.12-3776AB?style=flat-square&logo=python&logoColor=white) |
| vision | ![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square&logo=google&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=flat-square&logo=opencv&logoColor=white) |
| speech | ![Hex](https://img.shields.io/badge/Hex-111827?style=flat-square) ![VOSK](https://img.shields.io/badge/VOSK-FF6F00?style=flat-square) ![SoundDevice](https://img.shields.io/badge/SoundDevice-4CAF50?style=flat-square) |
| input | ![PyAutoGUI](https://img.shields.io/badge/PyAutoGUI-3776AB?style=flat-square&logo=python&logoColor=white) ![keyboard](https://img.shields.io/badge/keyboard-1f2937?style=flat-square) |
| math | ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white) |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ARCHITECTURE -->
## Architecture

```mermaid
flowchart LR
    user([User])
    cam(["Webcam<br/><sub>640x480, DirectShow</sub>"])
    mic(["Microphone<br/><sub>16 kHz mono</sub>"])
    subgraph iris["main.py"]
        mainloop["Main loop<br/><sub>capture, lock state, dispatch</sub>"]
        face["Face Mesh<br/><sub>every frame, iris landmarks</sub>"]
        hands["Hands<br/><sub>every 2nd frame, optional</sub>"]
        gaze["GazeEstimator<br/><sub>head + iris, One Euro</sub>"]
        detect["EAR / MAR detectors<br/><sub>blinks, winks, mouth hold</sub>"]
        speech["Speech thread<br/><sub>Hex CLI or VOSK</sub>"]
        q[("Text queue")]
    end
    hex(["Hex app<br/><sub>on-device transcription</sub>"])
    hot["keyboard hotkeys<br/><sub>Ctrl+Alt+E / Q</sub>"]
    os(["Windows<br/><sub>SetCursorPos, PyAutoGUI</sub>"])
    toast(["win10toast<br/><sub>status toasts</sub>"])

    user --> cam --> mainloop
    user --> mic
    mic --> hex
    mic -.->|"VOSK fallback"| speech
    mainloop --> face --> gaze
    face --> detect
    mainloop -.-> hands
    gaze -->|"cursor target"| os
    detect -->|"click, Alt+Tab, scroll"| os
    hands -.->|"drag, speed, pause"|  mainloop
    detect -->|"mouth hold: start / stop"| speech
    speech <-->|"dictation start / stop --print"| hex
    speech -->|"transcript"| q --> mainloop
    mainloop -->|"typed text"| os
    hot -.->|"pause, quit"|  mainloop
    mainloop -.-> toast
```

Every frame the main loop applies these rules in order:

1. If the quit hotkey was pressed, exit and clean up.
2. Mirror the frame, run Face Mesh, and run Hands on every 2nd frame when `HAND_TRACKING_ENABLED` is on.
3. Compute the lock: inputs are locked while recording, while the last recording is still being transcribed, while typing, while transcribed text is queued, or while paused.
4. Type any queued transcript one character at a time.
5. Check for prayer hands and toggle pause (1 s cooldown). Pausing releases a held mouse button.
6. If unlocked, apply hand gestures: right-hand gap sets speed, left-hand pinch drags. Eye tracking stops while dragging.
7. Update the adaptive EAR baseline and check the mouth hold. This runs even while locked, so you can stop a recording.
8. If unlocked, handle winks, move the gaze cursor, then count blinks into clicks.

```mermaid
sequenceDiagram
    actor U as User
    participant L as Main loop
    participant S as Speech thread
    participant H as Hex app
    participant Q as Text queue
    participant OS as Windows
    U->>L: hold mouth open 1.5 s
    L->>S: start thread, inputs locked
    S->>H: hex dictation start
    U->>H: speech from microphone
    U->>L: hold mouth open 1.5 s again
    L->>S: stop flag
    S->>H: hex dictation stop --print
    H-->>S: transcript on stdout
    S->>Q: transcript
    Q->>L: next frame picks it up
    L->>OS: pyautogui.write per character
    Note over U,OS: Text appears at the cursor, then inputs unlock
```

Limits and guarantees:

* Face, hand and speech models all run locally; Iris sends nothing over the network. Hex downloads its speech model on first run and checks for its own updates.
* Speech backend at startup: Hex if `hex.exe` is found and `hex start` answers, otherwise VOSK. With Hex, the VOSK model is not loaded, so startup skips the 15 to 30 s load.
* Each Hex command times out after 30 s (`HEX_TIMEOUT`); "no speech heard" types nothing.
* The cursor does not move until the neutral gaze is captured from the first 20 eyes-open frames.
* Gaze offset is clamped to 1.6 eye widths, and the cursor is frozen while both eyes are closed.
* Clicks and winks share a 1.0 s cooldown; a blink sequence ends 1.25 s after the last blink; scrolling is limited to one step per 0.3 s.
* Typing force-unlocks after 10 s if it gets stuck.
* On exit Iris releases a held mouse button, types any remaining transcript, and unregisters the hotkeys.
* Windows-specific pieces (SetCursorPos, DirectShow, win10toast, the launcher scripts) have fallbacks or are optional, but the app is built for Windows.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

* A working webcam
* Python 3.12. MediaPipe does not ship wheels for Python 3.13 or 3.14 yet. Your system default can stay newer; the steps below pin this project to 3.12 in a virtual environment.

### Installation

1. Clone the repo
   ```sh
   git clone https://github.com/teddycitrus/iris-application.git
   cd iris-application
   ```

2. Create a Python 3.12 virtual environment and install dependencies
   ```sh
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install "mediapipe==0.10.18" pyautogui scipy sounddevice vosk keyboard
   ```

Notes on the pinned install:

* `mediapipe==0.10.18` is pinned because newer builds dropped the legacy `solutions` face-mesh API this project uses. It pulls in a compatible `numpy<2` and `opencv-contrib-python`.
* Do not also install `opencv-python`. It conflicts with the `opencv-contrib-python` MediaPipe provides and breaks `cv2`.
* `keyboard` is optional and only enables the global hotkeys. Without it the app still runs and prints a note.
* `win10toast` is optional (`pip install win10toast`) and adds desktop toasts for pause, drag and recording state.

### Hex (Recommended for Dictation)

Install [Hex](https://anoma.ly/hex), a local voice dictation app, and Iris uses it automatically. From PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -Command "iwr https://anoma.ly/hex/install-windows.ps1 -OutFile install-windows.ps1; ./install-windows.ps1"
```

Iris finds `hex.exe` through the `HEX_EXE` environment variable, then the install in `%APPDATA%\hex`, then `PATH`, and starts Hex if it is not running. Hex's own Ctrl+Space shortcut keeps working alongside Iris.

### VOSK Speech Model (Optional Fallback)

Without Hex, dictation needs a VOSK model folder named `vosk-model-en-us-0.22` in the project root. Without it everything else runs and speech reports as unavailable.

Small model (about 40 MB, good for testing), from a Windows command prompt in the project folder:

```sh
curl -L -o vosk.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
tar -xf vosk.zip
ren vosk-model-small-en-us-0.15 vosk-model-en-us-0.22
del vosk.zip
```

For full accuracy, download `vosk-model-en-us-0.22` from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) and extract it into the project root (no rename needed). It takes 15 to 30 s to load at startup.

### Run

```sh
python main.py
```

Iris connects to Hex or preloads the VOSK model, prints the control scheme, waits 3 seconds, then starts. A `[perf] ~NN FPS` line prints every 2 seconds so you can confirm the loop rate. Press `Ctrl+C` in the terminal to stop, or `Ctrl+Alt+Q` from anywhere if `keyboard` is installed.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE -->
## Usage

**Eye and voice controls**

| input | action |
|---|---|
| Eye gaze | Move cursor |
| Double blink | Left click |
| Triple blink | Right click |
| Left wink | Alt+Tab |
| Right wink (cursor in top or bottom 30%) | Scroll up or down |
| Hold mouth open 1.5 s | Start speech recognition |
| Hold mouth open 1.5 s again | Stop recording and type the transcript |
| Ctrl+Alt+E | Pause or resume control (needs `keyboard`) |
| Ctrl+Alt+Q | Quit (needs `keyboard`) |

**Hand gestures** (when `HAND_TRACKING_ENABLED = True`)

| input | action |
|---|---|
| Prayer hands (palms together) | Pause or resume control |
| Left hand pinch | Click and drag; eye tracking pauses while dragging |
| Right hand thumb-index gap | Cursor speed (small gap is precise, large gap is fast) |

The console logs every detected action with a timestamp.

**Run at login**

The `scripts/` folder has launchers for an always-on setup:

* `scripts/run_iris.bat` runs the app with a visible console, using `.venv` and falling back to `py -3.12`.
* `scripts/start_iris_hidden.vbs` runs it with no console. Put a shortcut to it in `shell:startup` (Win+R, type `shell:startup`) so Iris starts at login and Ctrl+Alt+E is always available.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONFIGURATION -->
## Configuration

All settings are constants near the top of `main.py`:

| constant | default | effect |
|---|---|---|
| `ONE_EURO_MIN_CUTOFF` | `0.4` | Lower is steadier when holding still; try `0.25` if it is still twitchy |
| `ONE_EURO_BETA` | `0.06` | Raise if the cursor lags behind fast looks |
| `GAZE_SENSITIVITY_X` / `_Y` | `2.0` | Cursor travel per unit of gaze; raise to reach the edges with less movement |
| `GAZE_INVERT_X` / `_Y` | `False` | Flip if the cursor moves the wrong way |
| `GAZE_NEUTRAL_ADAPT` | `0.0` | Set around `0.003` to slowly re-center the neutral position |
| `HAND_TRACKING_ENABLED` | `True` | `False` disables all hand gestures and gives Face Mesh the full frame rate |
| `MOUTH_HOLD_TIME` | `1.5` | Seconds the mouth must stay open to toggle speech |
| `SPEECH_BACKEND` | `"auto"` | `"auto"` uses Hex when installed and falls back to VOSK; `"hex"` or `"vosk"` forces one |
| `HEX_TIMEOUT` | `30` | Seconds to wait for each Hex command |
| `TOGGLE_HOTKEY` / `QUIT_HOTKEY` | `ctrl+alt+e` / `ctrl+alt+q` | Global hotkeys |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ROADMAP -->
## Roadmap

- [x] Distance-invariant head and iris gaze with One Euro smoothing and blink freeze
- [x] Adaptive EAR baseline so blink and wink thresholds adjust at runtime
- [x] Input locking during transcription and typing
- [x] Global pause and quit hotkeys
- [ ] Per-user calibration flow to tune gaze range and sensitivity for different faces and lighting
- [ ] macOS and Linux support by replacing the Windows-only notification and cursor calls

See the [open issues](https://github.com/teddycitrus/iris-application/issues) for a full list of proposed features and known bugs.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

Contributions are welcome. If you have a suggestion, please fork the repo and open a pull request, or file an issue with the `enhancement` label.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a pull request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
## License

Released into the public domain under The Unlicense. See `LICENSE.txt` for more information.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

[@teddycitrus](https://github.com/teddycitrus)

Project Link: [https://github.com/teddycitrus/iris-application](https://github.com/teddycitrus/iris-application)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* [Hack The Valley X](https://hackthevalley.io/) for hosting and the Future Impact award
* [MediaPipe Face Mesh](https://ai.google.dev/edge/mediapipe/solutions/guide) for landmark detection
* [Hex](https://anoma.ly/hex) for on-device dictation
* [VOSK](https://alphacephei.com/vosk/) for offline speech recognition
* [One Euro Filter](http://cristal.univ-lille.fr/~casiez/1euro/) for the smoothing algorithm
* [Img Shields](https://shields.io) for badges

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & BADGES -->
[contributors-shield]: https://img.shields.io/github/contributors/teddycitrus/iris-application.svg?style=for-the-badge
[contributors-url]: https://github.com/teddycitrus/iris-application/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/teddycitrus/iris-application.svg?style=for-the-badge
[forks-url]: https://github.com/teddycitrus/iris-application/network/members
[stars-shield]: https://img.shields.io/github/stars/teddycitrus/iris-application.svg?style=for-the-badge
[stars-url]: https://github.com/teddycitrus/iris-application/stargazers
[issues-shield]: https://img.shields.io/github/issues/teddycitrus/iris-application.svg?style=for-the-badge
[issues-url]: https://github.com/teddycitrus/iris-application/issues
[license-shield]: https://img.shields.io/github/license/teddycitrus/iris-application.svg?style=for-the-badge
[license-url]: https://github.com/teddycitrus/iris-application/blob/main/LICENSE.txt
