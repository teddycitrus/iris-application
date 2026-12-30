# Models

| file | what it does | origin | terms |
|---|---|---|---|
| `face_detector.tflite`, `face_landmarks_detector.tflite` | find the face, place 478 landmarks | MediaPipe, unchanged | Apache 2.0 |
| `gaze_eyes` | gaze from a 256x64 strip with both eyes | FAZE encoder (Park et al., ICCV 2019), trained further for Iris | NVIDIA Source Code License, see `LICENSE-FAZE.txt`: research and evaluation only |
| `gaze_eye` | gaze and certainty from 160x96 around one eye | ResNet18 trained on ETH-XGaze (hysts/ptgaze-eth-xgaze-resnet18, MIT, Copyright (c) 2017 hysts), trained further for Iris | non-commercial, like the data below |

The two gaze models are derivative works. They may only be used non-commercially, whatever the licence of the code around them.

## Training

Data: MPIIFaceGaze (12 of its 15 people, CC BY-NC-SA 4.0) and the dot tests and Fitts task of the WebGazer ETRA 2018 dataset (39 of its 51 people, published without a licence statement). Eight people were left out because no screen geometry fitted their recordings, and three and four people were held out to choose settings. The recordings used for the results in the main README (OSF qh8kx) never trained a network. The settings of the filter, the click rules and the calibration fit were chosen on them, so those parts have no separate test set.

Labels for the second dataset: every video was synchronised to its event log by the best linear fit, each person's screen model was fitted, looks further off than 2.2 times that person's median were dropped, and the label is the gaze angle that this model maps exactly onto the target.

Objective: the error after calibration, not the error itself. Each step takes 4 people and 44 frames of each. A small affine correction is fitted on 16 frames, and the loss is the error on the other 28, which come from different looks. Images are mirrored, shifted, scaled, rotated, blurred, relit and given noise.

| | `gaze_eyes` | `gaze_eye` |
|---|---|---|
| steps, optimizer | 1500, AdamW, one cycle | 1500, AdamW, one cycle |
| peak learning rate | 1e-4 (1e-3 for the small correction head) | 2e-4 |
| final weights | exponential average, 0.995 | exponential average, 0.995 |
| held-out people before, after | 3.41 to 3.04 deg, 2.78 to 2.33 deg | 7.99 to 2.76 deg, 2.81 to 1.57 deg |
| the same with the head turned | not measured | 10.48 to 3.62 deg, 8.06 to 3.48 deg |

The two columns were scored on different selections of frames, so compare before and after and not the columns. `gaze_eye` started from the weights of the brow-to-nose network it replaces. Half of its steps calibrate on frames with the head in its usual place and score frames with it turned.

`gaze_eyes` takes an RGB image as uint8 (1, 64, 256, 3), evaluates it and its mirror image, and returns the average (yaw, pitch) in radians in the frame of that view. `gaze_eye` takes the user's right and left eye as uint8 (2, 96, 160, 3) and the head's yaw and pitch relative to each view in radians (2, 2). It returns (yaw, pitch, weight) for each eye; the weights add up to 1.

## A network of your own

If `%LOCALAPPDATA%\iris` holds a `gaze_eye.xml` and `gaze_eye.bin`, Iris uses them in place of the shipped ones and asks for a new calibration. It never writes them itself.
