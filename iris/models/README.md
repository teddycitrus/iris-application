# Models

| file | what it does | origin | terms |
|---|---|---|---|
| `face_detector.tflite`, `face_landmarks_detector.tflite` | find the face, place 478 landmarks | MediaPipe, unchanged | Apache 2.0 |
| `gaze_eyes` | gaze from a 256x64 strip with both eyes | FAZE encoder (Park et al., ICCV 2019), trained further for Iris | NVIDIA Source Code License, see `LICENSE-FAZE.txt`: research and evaluation only |
| `gaze_nose` | gaze from a 224x160 view from the brows to the tip of the nose | ResNet18 trained on ETH-XGaze (hysts/ptgaze-eth-xgaze-resnet18, MIT, Copyright (c) 2017 hysts), trained further for Iris | non-commercial, like the data below |

The two gaze models are derivative works. They may only be used non-commercially, whatever the licence of the code around them.

## Training

Data: MPIIFaceGaze (12 of its 15 people, CC BY-NC-SA 4.0) and the dot tests and Fitts task of the WebGazer ETRA 2018 dataset (39 of its 51 people, published without a licence statement). Eight people were left out because no screen geometry fitted their recordings, and three and four people were held out to choose settings. The recordings used for the results in the main README (OSF qh8kx) never trained a network. The settings of the filter, the click rules and the calibration fit were chosen on them, so those parts have no separate test set.

Labels for the second dataset: every video was synchronised to its event log by the best linear fit, each person's screen model was fitted, looks further off than 2.2 times that person's median were dropped, and the label is the gaze angle that this model maps exactly onto the target.

Objective: the error after calibration, not the error itself. Each step takes 4 people and 44 frames of each. A small affine correction is fitted on 16 frames, and the loss is the error on the other 28, which come from different looks. Images are mirrored, shifted, scaled, rotated, blurred, relit and given noise.

| | eyes | nose |
|---|---|---|
| steps, optimizer | 1500, AdamW, one cycle | 1500, AdamW, one cycle |
| peak learning rate | 1e-4 (1e-3 for the small correction head) | 2e-4 |
| final weights | exponential average, 0.995 | exponential average, 0.995 |
| held-out people before, after | 3.41 to 3.04 deg, 2.78 to 2.33 deg | 7.01 to 3.41 deg, 3.14 to 2.25 deg |

Both graphs take an RGB image as uint8 (1, height, width, 3), evaluate it and its mirror image, and return the average (yaw, pitch) in radians in the frame of that view.
