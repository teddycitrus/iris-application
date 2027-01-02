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
    Hands-free computer control with eye gaze and blinks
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
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#controls">Controls</a></li>
        <li><a href="#settings">Settings</a></li>
        <li><a href="#calibration">Calibration</a></li>
        <li><a href="#getting-the-best-accuracy">Getting the Best Accuracy</a></li>
        <li><a href="#sample-tasks">Sample Tasks</a></li>
        <li><a href="#run-at-login">Run at Login</a></li>
      </ul>
    </li>
    <li><a href="#measured-results">Measured Results</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

<img width="800" alt="Iris demo at double speed: the cursor lands on each rectangle the user looks at, then a button is outlined, picked and clicked with a double blink; the corner shows both eyes, the error and a heat map of the gaze" src="docs/demo.gif" />

Iris turns an ordinary webcam into an eye mouse for Windows. The cursor goes where you look, and blinks click. Everything runs on the laptop. Built at Hack The Valley X at UTSC, where it won the Future Impact category and placed 4th overall.

* **Gaze cursor**: two small networks that see nothing but the eyes give a gaze ray, and geometry turns it into a point on your screen. The head pose is only used to cut out the eyes and to cancel head movement
* **Per-user calibration**: about a minute and a half of looking at dots, crouched forward and sitting back, with the chair pulled in and out, fits a model of your eyes, camera and screen, then tests itself on dots it has not seen
* **Follows your posture**: your distance, height and head tilt, read from the face in every frame, decide which correction applies, and it blends from one way of sitting to the next while you move
* **Steady cursor**: a fixation filter holds still while you look at something and jumps when you look away, instead of trailing behind
* **Picks buttons for you**: the buttons near your gaze are outlined and take turns being selected, so small ones side by side can be clicked without pixel precision
* **Remembers how you sit**: the last six good calibrations count a little in every new one, which helps in seats the new one never saw
* **Keeps learning**: every click with the real mouse, and every button you pick, corrects the calibration for how you sit now
* **Light**: 30 frames per second on about a third of one CPU core on a laptop with an NPU

<p align="right">(<a href="#readme-top">back to top</a>)</p>

### Built With

| layer | tools |
|---|---|
| language | ![Python](https://img.shields.io/badge/Python_3.10+-3776AB?style=flat-square&logo=python&logoColor=white) |
| inference | ![OpenVINO](https://img.shields.io/badge/OpenVINO-0071C5?style=flat-square&logo=intel&logoColor=white) (NPU, GPU or CPU) |
| models | ![MediaPipe](https://img.shields.io/badge/MediaPipe_face_landmarks-0097A7?style=flat-square&logo=google&logoColor=white) ![Gaze](https://img.shields.io/badge/two_gaze_networks-444444?style=flat-square) (see [`iris/models`](iris/models/README.md)) |
| capture and math | ![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=flat-square&logo=opencv&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) |
| input | ![Win32](https://img.shields.io/badge/Win32_user32-0078D4?style=flat-square) |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ARCHITECTURE -->
## Architecture

```mermaid
flowchart LR
    cam(["Webcam<br/><sub>1280x720 NV12</sub>"])
    subgraph vision["Per frame (tracker.py)"]
        camera["Camera thread<br/><sub>newest frame, no repeats</sub>"]
        face["Face landmarks<br/><sub>crop placed by the last frame</sub>"]
        gaze["Gaze ray<br/><sub>each eye + both eyes + head pose</sub>"]
        lids["Lids<br/><sub>openness, blink freeze</sub>"]
    end
    subgraph control["Controller (app.py)"]
        model["Screen model<br/><sub>ray meets screen plane</sub>"]
        filter["Fixation filter<br/><sub>average + change test</sub>"]
        picker["Button picker<br/><sub>takes turns, 1.25 s each</sub>"]
        gestures["Gestures<br/><sub>blinks, winks, holds</sub>"]
    end
    finder["Button search thread<br/><sub>elements.py</sub>"]
    pointer["Pointer thread<br/><sub>120 Hz glide</sub>"]
    tasks["Sample tasks<br/><sub>demo.py, own process</sub>"]
    store[("calibration.json")]
    choices[("settings.json")]
    win(["Windows<br/><sub>cursor, clicks, keys</sub>"])

    cam --> camera --> face --> gaze -->|"ray + eye position"| model
    face --> lids --> gestures
    model -->|"px"| filter --> picker --> pointer --> win
    picker <-->|"point, buttons"| finder
    finder -.->|"UI Automation"| win
    picker -->|"outlines"| win
    gestures -->|"click, scroll, Alt+Tab"| win
    store <-->|"fit, clicks"| model
    choices -->|"what each blink does"| gestures
    win -.->|"real mouse clicks"| model
    tasks -.->|"where to look"| control
```

What happens to every frame, in order:

1. The camera thread keeps only the newest frame, in the camera's own NV12 layout. A repeated frame is dropped before any work is done.
2. MediaPipe's landmark network runs on a crop placed by the previous frame. The face detector runs only when there is no such crop. After 2 s without a face Iris checks about 5 times a second.
3. Head pose comes from 16 points on the eye corners and nose. It says where the eyes are and how the head is turned, and never moves the cursor by itself.
4. The eyes are cut out as seen from straight ahead at 60 cm: 160x96 around each eye, and a 256x64 strip with both. The first network reads one eye at a time and says how much to trust it, so an eye hidden by a turned head counts less. The strip network adds 40%. Without an NPU or GPU only the first one runs.
5. The gaze ray is intersected with the screen plane, using the twelve numbers calibration found for you. What those get wrong for the way you sit right now is added on top: the misses of the calibration dots, those seen from a similar seat counting most.
6. A blink is a quick dip and rise of both lids, measured as a share of how open they were a moment before, so it counts even when no frame shows the eye shut, and at the bottom of the screen, where the lids are half down already. A small bounce on the way, or a stop on the way down followed by a second fall, makes it two, because between quick blinks the eye hardly opens. How deep and how close together is learned from you. Clicks need the eyes to have rested for 0.4 s first, or an item to have been outlined for 0.3 s, because people blink while they look around.
7. The fixation filter averages the current resting point (up to 75 samples). It restarts when recent samples disagree with older ones by more than chance, measured in units of your own noise, and at least two samples must agree. After 2 s on one point it no longer creeps downwards, because lids droop while staring.
8. When the eyes have rested for 0.35 s, a second thread asks Windows what can be clicked around that point. Title bars that programs draw themselves are measured pixel by pixel with hit tests. One item is selected at once. Several take turns for 1.25 s each, starting with the nearest, for three rounds. Looking away ends it.
9. The pointer thread glides the real cursor there at 120 Hz and sleeps while it rests.

```mermaid
sequenceDiagram
    actor U as User
    participant T as Tracker
    participant C as Controller
    participant P as Pointer
    participant W as Windows
    U->>T: looks at a button
    T->>C: gaze rays, 30 per second
    C->>C: two samples agree on a new resting point
    C->>P: aim
    P->>W: SetCursorPos at 120 Hz until it arrives
    U->>T: closes both eyes
    T->>C: lids closed, gaze not trusted
    C->>C: remember where the cursor was
    U->>T: opens, closes, opens
    C->>C: 0.35 s without a third blink
    C->>P: jump back to the remembered spot
    C->>W: left click
    Note over U,W: The click lands where the user was looking before blinking
```

Calibration solves for physical quantities, not free regression weights:

```mermaid
flowchart LR
    dots["27 still dots<br/><sub>9 in each of 3 seats, dark and bright screen</sub>"] --> rows["One robust row per dot<br/><sub>ray, eye position, target</sub>"]
    head["Moving dot, head circle<br/><sub>25 s, in the last seat</sub>"] --> rows
    rows --> fit["Maximum a posteriori fit<br/><sub>eye axis, lens, tilt, offset, gain</sub>"]
    fit --> shift["Correction per posture<br/><sub>what the fit leaves at each dot</sub>"]
    shift --> check["6 unseen dots<br/><sub>2 per posture, error shown</sub>"]
    check -->|"good"| final["Refit on everything"] --> blinks["Blink practice<br/><sub>5 double blinks</sub>"]
    check -->|"poor"| dots
    clicks(["Mouse clicks and<br/>picked buttons"]) -.-> final
    refresh(["Refresh: 5 dots, moving dot<br/><sub>on request, or at the start after an hour</sub>"]) -.-> final
    past[("history.json<br/><sub>last 6 good calibrations</sub>")] -.-> fit
```

Limits and guarantees:

* All processing is local and Iris never uses the network.
* A refresh starts a new sitting: the older dots and clicks, at most 600, then only count as memory. If the moving dot was not followed, the five still dots do so only when they are all off the same way by more than 90 px; otherwise they are learned like clicks.
* No image is ever stored. `calibration.json` and `history.json` in `%LOCALAPPDATA%\iris` hold gaze rays, eye positions and screen points.
* A picked button is asked where it is right before the click. If it no longer covers the spot, or another window does, nothing is clicked.
* A blink within 0.3 s after the selection moved on counts for the item before.
* The button search reads positions and names of controls near the gaze and stores nothing. Most programs are asked what lies at points around the gaze, for up to 0.45 s. Chrome, Edge and programs built on them are asked for the list of everything clickable they show, which took 65 to 235 ms on a busy page.
* The cursor freezes during blinks, while no face is visible, and when you look more than 20% of the screen size past its edge.
* Moving the real mouse takes over at once; gaze waits 1.5 s before it moves the cursor again.
* The sample tasks run in a process of their own, so their buttons are found and clicked like those of any program. It closes when Iris stops, also after a crash.
* While paused, gaze and blinks do nothing. A drag is let go first, also on exit.
* At most the last 40 such clicks are kept for learning, and one more than 350 px from the estimated gaze is ignored.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

* Windows 10 or 11 and a webcam
* Python 3.10 or newer (tested on 3.12 and 3.14)
* An Intel NPU or GPU is used when present. On the CPU alone Iris runs only the eye network, at about 23 frames per second on a little over one core.

### Installation

```sh
git clone https://github.com/teddycitrus/iris-application.git
cd iris-application
py -m venv .venv
.venv\Scripts\pip install -e .
```

The first start compiles the models for your NPU or GPU, which can take half a minute. Later starts take about 4 seconds.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE -->
## Usage

```sh
.venv\Scripts\python main.py
```

The first run opens the calibration. After that Iris starts with the saved one. If that is over an hour old, a refresh of about 25 s comes first: five dots on a dark screen, then a dot that moves across a bright one. Every sitting shifts the cursor, and a bright screen moves it down by another 50 px on average. In five rounds of one user, each after sitting down again, the saved calibration was 99 px off, 82 px with the five dots and 57 px with both. Esc skips it.

| option | effect |
|---|---|
| `--calibrate` | calibrate again before starting |
| `--click long` | left click with one long blink (0.4 to 1.0 s) instead of a double blink |
| `--nudge` | fine-tune the resting cursor by turning the head: 20 px per degree past the first 1.5. Blink clicks on such spots then teach the calibration too |
| `--no-pick` | do not outline and step through nearby buttons |
| `--show` | show the camera picture, the eye pictures, a heat map and the trace of the gaze in the bottom left corner; none of it is stored |
| `--demo` | run the [sample tasks](#sample-tasks), then quit |
| `--camera N` | use another camera |
| `--verbose` | print frame rate and CPU load every 5 s |

### Controls

| input | action |
|---|---|
| Look | move the cursor |
| Rest the eyes near buttons | outline them and select one after the other |
| Double blink | left click |
| Triple blink | right click |
| Four blinks | pick up to drag; a double blink drops |
| Left wink | Alt+Tab |
| Hold a right wink with the cursor in the top or bottom 30% | scroll up or down |
| Close both eyes 2 s, until the first tone | pause or resume |
| Close both eyes 4 s, until the second tone | refresh the calibration, 25 s |
| Ctrl+Alt+E, R, C, Q | pause, refresh, calibrate, quit |

### Settings

`%LOCALAPPDATA%\iris\settings.json` is written on the first start. Changes count from the next start.

| setting | default | allowed |
|---|---|---|
| `left_click`, `right_click`, `drag`, `alt_tab` | `double blink`, `triple blink`, `four blinks`, `left wink` | those four, `long blink`, `none` |
| `pick_buttons` | `true` | `true`, `false` |
| `seconds_per_button` | `1.25` | 0.5 to 5 |
| `rounds` | `3` | 1 to 20 |

### Calibration

Look at each dot with your eyes. Iris asks you to crouch forward, then to sit back with the chair pulled in, then with the chair where it usually is, and shows dots in each, on a dark and on a bright screen. They start once you are there and hold still; Space goes on right away. A dot counts from the moment your eyes reach it. In the last seat you also follow a moving dot, then keep your eyes on one and turn your head in a slow circle. Iris then shows the six test dots, where it thought you were looking, and the average error. A poor result repeats by itself and says what is probably wrong. Last, double blink a few times the way you naturally do. If nobody is in front of the camera for a minute, the calibration closes itself.

Refresh whenever the cursor has drifted, for example after changing how you sit. Clicking things with the real mouse and picking outlined buttons do the same job without being asked. A blink click on nothing in particular teaches nothing, because it would only confirm its own error.

### Getting the Best Accuracy

* Light your face from the front. When it is dark, or bright behind you, the camera slows down and the picture gets noisy: one user went from 85 to 181 px at 20 frames per second. `--show` displays the rate, in orange below 24.
* In a dark room, keep something bright on the screen. With the light off and a dark screen the camera did not find the face at all.
* Sit in front of the camera, 40 to 70 cm away.
* Avoid reflections on glasses.

### Sample Tasks

```sh
.venv\Scripts\python main.py --calibrate --demo
```

Ten rectangles light up one after the other to be looked at, 2.5 s each, then six buttons to be double blinked on. They begin when you double blink on Start or press Space, which leaves time to start a screen recorder. Esc quits at any point. The bottom left corner shows both eyes as the networks get them, the heat map and trace of the gaze, and the error: the distance from the cursor to the middle of what is lit, over the last 20 s. Every new target makes a peak while the eyes are on their way. The average covers the rectangles only, from 1 s after each lights up, because the button picker puts the cursor on the buttons. The log lists the error of every target, with and without smoothing.

### Run at Login

`scripts/run_iris.bat` starts Iris with a console. `scripts/start_iris_hidden.vbs` starts it without one; put a shortcut to it in `shell:startup` to have it at every login.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MEASURED RESULTS -->
## Measured Results

**Accuracy.** Webcam recordings of 16 people that never trained a network, replayed through the whole app: calibrate once, then look at known points for up to half an hour. Pixels on a 1920 px wide screen, median over people (mean in brackets). The filter, click and calibration settings were tuned on these same recordings.

| | distance from the point looked at | worst person | wander while resting | frames without any movement |
|---|---|---|---|---|
| Iris 2.0 | 666 (661) | 680 | 14 (15) | 9% |
| Iris 3 | **126 (129)** | 273 | 22 (34) | 58% |

Iris 2.0 looks steady because it hardly follows the eyes: while they covered the whole screen, its cursor covered 31 px. On a 14 inch laptop 126 px is about 2 cm, or 2.3 degrees. The best person averaged 44 px. These people sat in one place, so the correction per posture does nothing for them. An earlier version that also looked at the nose reached 102 (115) px on these people, who sat still, and was the worst of all networks once a head turned.

What is left is mostly drift: people shift in their seats after calibrating. Learning removes it. Offset of the resting cursor in the last recording, half an hour after calibration:

| clicks learned from | median (mean) |
|---|---|
| none | 118 (127) |
| 4 | 72 (86) |
| 13 | **65 (81)** |

**Filter.** The same recorded gaze through each smoother this project has used:

| filter | jitter, px | movement per frame, px | false hops per minute | delay, median and 90th percentile |
|---|---|---|---|---|
| none | 62 | 35 | 526 | 0, 33 ms |
| average + 48 px deadzone (2025) | 38 | 4.1 | 131 | 363, 687 ms |
| One Euro (Iris 2.0) | 60 | 25 | 303 | 0, 35 ms |
| One Euro + 30 px deadzone | 39 | 5.5 | 76 | 95, 201 ms |
| fixation filter (Iris 3) | **20** | **3.2** | **14** | 33, 232 ms |

**Clicks.** Ordinary viewing, nobody trying to click:

| | false clicks per hour | wait after the last blink |
|---|---|---|
| Iris 2.0 | 127 | 1.25 s |
| double blink | 32 | 0.35 s |
| `--click long` | 0 (none in 62 minutes) | none |

Natural double blinks recognised, by how far the lids were open before, as a share of wide open. These are 23 real double blinks of one user, moved to other lid heights and played at 20 frames per second, 0.5 or 2.5 s after a glance there. The detector was tuned on them.

| recognised, % | 100% | 85% | 75% | 65% | 55% |
|---|---|---|---|---|---|
| drop measured against wide open (until January 2027) | 71 | 62 | 56 | 0 | 0 |
| drop measured against the moment before | 91 | 91 | 91 | 89 | 89 |

On a later evening the same user double blinked on cue 18 times, 15 of them with the eyes at an edge of the screen: 15 of the 18 were recognised, and all since a stop on the way down counts and low lids are no wink. Those two rules were made from the misses. On an hour of other people it adds one false double blink at most.

**Cost.** Intel Core Ultra 7 258V on battery, 1280x720, face in view, without the button search. The webcam driver adds 5 to 8% of a core.

| | frames per second | share of one core | memory |
|---|---|---|---|
| Iris 2.0, vision only | 22 | 101% | 229 MB |
| Iris 3 on the NPU | 30 | **31%** | 181 MB |
| Iris 3 on the GPU | 30 | 55% | 533 MB |
| Iris 3 on the CPU, one network only | 23 | 114% | 221 MB |

| stage, NPU | time per frame | CPU time |
|---|---|---|
| face landmarks | 4.6 ms | 2.8 ms |
| head pose, three views, two gaze networks | 11.5 ms | 5.1 ms |
| lids, screen model, filter | 0.1 ms | 0.1 ms |
| looking for a lost face | 2.0 ms | 1.3 ms |

Reproduce with `python -m bench.replay osf.zip` (the script names the 2 GB download) and `python -m bench.speed --app`.

What these numbers do not cover: the 16 people hardly turned their heads. One real user kept looking at single dots while turning the head by up to 50 degrees. There the shipped networks were off by 375 px on average, and by 278 px after training on that user's own pictures, tested on dots that were kept out.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ROADMAP -->
## Roadmap

- [x] Per-user calibration with a measured error
- [x] Head movement compensation
- [x] Runs on current Python versions without MediaPipe's runtime
- [ ] macOS and Linux input backends

See the [open issues](https://github.com/teddycitrus/iris-application/issues) for proposed features and known bugs.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

1. Fork the project and create a branch
2. Read `MISTAKES.md`, which lists what has already been tried and why it lost
3. Run `python -m pytest`; for changes to the gaze path also run `python -m bench.replay`
4. Open a pull request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
## License

Distributed under the MIT License. See `LICENSE` for more information.

The models are separate works with their own terms:

| model | source | terms |
|---|---|---|
| `face_detector.tflite`, `face_landmarks_detector.tflite` | MediaPipe | Apache 2.0 |
| `gaze_eyes` | trained further from [FAZE](https://github.com/NVlabs/few_shot_gaze) | NVIDIA Source Code License: research and evaluation only, no commercial use |
| `gaze_eye` | trained further from an ETH-XGaze ResNet18 | non-commercial, like its training data |

Training data, method and notices are in [`iris/models/README.md`](iris/models/README.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

[@teddycitrus](https://github.com/teddycitrus)

Project Link: [https://github.com/teddycitrus/iris-application](https://github.com/teddycitrus/iris-application)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

* [Hack The Valley X](https://hackthevalley.io/) for hosting and the Future Impact award
* Park et al., [Few-Shot Adaptive Gaze Estimation](https://arxiv.org/abs/1905.01941) (ICCV 2019), and Zhang et al., [ETH-XGaze](https://arxiv.org/abs/2007.15837) (ECCV 2020), for the networks Iris builds on
* Zhang et al., [MPIIFaceGaze](https://www.perceptualui.org/research/datasets/MPIIFaceGaze/), Papoutsaki et al., [WebGazer ETRA 2018](https://webgazer.cs.brown.edu/data/), and Saxena et al., [OSF qh8kx](https://osf.io/qh8kx), for the data behind every number above
* [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/guide) for face landmarks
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
[license-url]: https://github.com/teddycitrus/iris-application/blob/main/LICENSE
