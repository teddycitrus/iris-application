# Mistakes and abandoned approaches

Read this before changing anything in the gaze stack. Each entry says what was tried, what happened (with a number where one exists), and the rule that follows. Add an entry whenever an experiment loses.

## Before the rebuild

### Gaze signal

1. **Fixed gain from an iris ratio to the screen** (Oct 2025: `H_RANGE 0.20-0.80`, `V_RANGE 0.40-0.60`, gain 1.5, x1.15 vertical). Every face, camera angle and seat needs different numbers. Rule: no hand-tuned gaze ranges; the mapping is fitted per user.
2. **Vertical gaze from the iris height in the whole image** (`avg_iris_y`). It measured how high the head was, not where the eyes pointed.
3. **Yaw correction by a magic constant** (`yaw / 40 * 0.05 * 0.5`) on top of the same signal. Rule: head compensation is learned from data or derived from geometry.
4. **Head pose times 1.5 plus iris times 1.0** (Iris 2.0). The nose dominates the sum, so it is a head mouse with a small gaze term. It also needs a "neutral" captured from the first 20 frames, wherever the user happened to look.
5. **Integer pixel landmarks** (`int(x * w)`) for eye geometry. The iris travels about 6 camera pixels across the whole screen, so rounding to 1 px throws away about a sixth of the range.
6. **Quadratic ridge on MediaPipe iris ratios plus head pose, 9 points x 1 s** (`grasp_test`, Oct 30 2026). On a real face it validated at 316 px (6.5 deg) mean error with 383 px of per-frame scatter. Iris `h` spanned only 0.47 to 0.58 of the eye width over the full screen; 0.3 px of landmark noise is about 100 px of cursor. No filter can rescue that. The head terms were worse still: fitted on a still head, the same recipe replayed on recorded video lands about 2300 px away as soon as the head shifts, which is why the cursor flew around. Rule: fix the precision of the front end first, and let geometry handle the head.
7. **Choosing the weakest ridge from too few points.** The same run picked alpha 0.001 with 15 columns and 14 targets, so eye, squared and head terms fitted each other's noise with huge opposing weights. Rule: the regularizer is scored on held-out targets and the grid extends well past the chosen value at both ends.

### Smoothing

8. **EMA with alpha 0.15**. Lags every movement and still jitters.
9. **48 px deadzone on the output, then 30 px**. The cursor sticks and then hops. Rule: stability comes from detecting fixations, not from ignoring movement.
10. **One Euro on the raw point with a large beta** (0.06 per px/s). Landmark noise has speed too, so beta opens the filter on noise. On real gaze traces Iris 2.0's setting left 60 of 62 px of jitter and 303 hops a minute: it was switched off in practice. With beta 0.0007 it is calmer but settles 120 to 250 ms late with 25 to 45 px of wander.

### Capture

11. **DirectShow because it "delivers higher FPS"**. Measured on this laptop: DirectShow 14 to 15 FPS and 3 to 5 s to open. Media Foundation opens in about 1 s.
12. **Trusting the reported FPS.** In low light the sensor drops to about 14 FPS and Media Foundation, asked for RGB, repeats frames to fill the gap: 43 of 89 consecutive frames were bit-identical. Processing them doubles the cost and feeds the filter fake zero velocity. Rule: capture raw NV12 (no repeats, and 5% of a core instead of 23%) and still drop any identical frame.
13. **Blaming resolution.** Error against image height, 15 people: 320p 2.14 deg, 480p 2.05, 576p 2.04, 720p 2.02. 720p is already on the plateau, so 1080p only costs CPU. (These people trained the correction head, so read the trend and not the values.)

### Scope

14. **Tracking hands every other frame** for speed, drag and pause. Measured: 31 ms of CPU per detection with no hand in view, against 9 ms for the whole face mesh. It was the most expensive thing in the app and is not needed to point with the eyes.
15. **pyautogui for cursor movement** with its default 0.1 s pause, which capped the cursor at 10 updates per second.
16. **Accuracy verified only with synthetic input.** `grasp_test` passed 38 tests and was unusable on a real face. Rule: accuracy claims come from real faces with known targets (`python -m bench.replay`).
17. **A 1.25 s blink timeout and a 0.70 eye-openness threshold.** Replayed on 83 minutes of ordinary viewing this makes 127 false clicks an hour, and every real click arrives 1.25 s late. Rule: change click rules only with false clicks per hour in hand.

## During the rebuild (Dec 29 2026)

### Gaze network

18. **Other pretrained gaze networks as the only front end.** Same 9 calibration samples and the same geometry, two people: FAZE encoder 2.3 deg, ETH-XGaze ResNet18 4.1, OpenVINO gaze-estimation-adas-0002 5.8. GazeFollower's public weights reached 9.1 with ridge on its 258 features. adas-0002 is the only one with a permissive licence; it was not close. Superseded in part by 43: the ResNet18 is worth a lot as a second opinion.
19. **Raw head features next to the gaze ray in a regression.** With 9 samples it doubles the error (2.6 to 6.3 deg). Rule: head position enters through geometry only.
20. **More test-time crops** (jitter, scales, up to 10 passes). One mirrored pass gains 3 to 5%; ten passes gain nothing more.
21. **BGR input or no histogram equalization** for the gaze network: 0.6 to 1.2 deg and 0.2 to 0.5 deg worse.
22. **Training the correction head longer, wider, or on more people.** 600 steps on MPIIFaceGaze alone is as good as 2500 steps with 12 more people. More of the same data is not the bottleneck.
23. **Predicting drift from head position, head pitch or lid opening.** No pattern holds across people; every version makes unseen people worse (1.65 to 2.01 deg with all of them). Rule: drift is corrected from evidence (mouse clicks, refresh dots), not predicted.
24. **Counting every video frame as an independent calibration sample.** One second of staring is one measurement with one bias. Counting 1200 frames let bad data push the model far outside physical limits. Rule: one condensed row per dot.
25. **Judging NPU accuracy on random images.** It looked 1 deg off; on real eye strips the difference is 0.012 deg.

### Smoothing

26. **Clipping surprising samples inside the average.** It slows every arrival and does not remove glitches. Rule: a jump needs two samples that agree.
27. **Shrinking the averaging gain by the noise correlation.** Calmest filter of all, but one move in ten took over 400 ms. The mean may stay uniform; only the evidence has to be discounted.
28. **Published thresholds** (1 deg saccade detection). At webcam noise they fire hundreds of times a minute. Rule: thresholds are in units of the user's own measured noise.
29. **Scoring a filter across the next saccade.** The first real-data scores were wrong because the window ended after the eyes had already left.

### Interaction

30. **Snapping clicks to the nearest button.** In real window layouts it raises the hit rate of small targets from about 20 to 40% at typical gaze error, but the misses press a different button. Not shipped. Since Dec 30 the buttons take turns being selected instead, so the user has the last word (`picker.py`).
31. **Loading all OpenVINO devices to see which exist.** That alone costs 350 MB. Rule: try the NPU and fall back.
32. **Converting the whole frame to RGB to look for a lost face.** 17 ms of CPU per frame while nobody is there; shrinking first takes 2.7 ms.

### Calibration

33. **Static dots only.** Sixteen still dots give 133 px on later fixations; following one moving dot around the screen for 24 s gives 115, both together 102.
34. **Plain Gauss-Newton for the fit.** One difficult person (camera far to the side, no vertical signal) ended with a cost 16 times worse than the starting values and an error of 9306 px. Rule: a step must improve the fit to be taken.
35. **Tuning the fit on typical people only.** Medians hid that person completely; the mean showed it. Rule: always look at the worst case next to the median.
36. **A personal correction in the network's embedding space**, ridge or RBF on the user's own calibration frames. Median 121 to 115 px and better for 11 of 16 people. Too little for a second model per user.

### Found by replaying whole recordings and by review

37. **Calling an eye closed at half its usual opening.** Looking at the bottom of the screen lowers the lids to exactly that, so the app thought one person had shut their eyes and paused itself. True closures go below 0.2. Rule: closed is below 0.4, and long natural closures are counted before a threshold is chosen.
38. **Pausing after 1.2 s of closed eyes.** The longest natural closure in 83 minutes was 1.55 s. Now 2 s.
39. **Reading the cursor before taking the lock.** The pointer thread moved it in between, and the app mistook its own movement for the real mouse in up to one look in ten.
40. **Clicking where the cursor is when the lids close.** Right after a look the cursor is still gliding. The click belongs where it is heading.
41. **Raising exceptions inside tkinter callbacks.** They are swallowed, and a fullscreen window without a cursor stays behind.
42. **Editing the live calibration during a refresh.** Ignoring the dots took the error from 29 to 113 px, and it was saved. Rule: work on a copy and reject what does not fit.

## Second round (Dec 29 and 30 2026)

43. **Stopping at one network because it won.** Averaging in a weaker but independent one cut the error left after recentering from 88 to 70 px before any training. Rule: compare errors, not only scores; different mistakes cancel.
44. **Training only the last layer.** Training both networks end to end for the error after calibration, on 51 instead of 15 people, took the mean error of unseen people from 172 to 115 px and the worst from 782 to 282. The head-only runs (22) had plateaued because the features were frozen, not because the data was used up.
45. **Assuming the second network needs the whole face.** Cut down to brows and nose it was much worse at first (7.2 against 3.4 deg), but after training it beat the eye network on unseen people (120 against 133 px).
46. **Learning from every blink click.** Those clicks sit where the estimate already was and only confirm its error. A click on a spot the user nudged the cursor to is as good as a mouse click.
47. **Deleting the lab after the first round.** Recreating data, environment and caches cost an hour.

## First use by a real person (Dec 30 2026)

48. **Steering with the head, even for the last bit.** The head nudge was on by default. The user's verdict: the face can point anywhere, only the eyes count. Replayed without it the error is the same (102 px). Rule: the head pose may cancel head movement and never move the cursor, unless asked for with `--nudge`.
49. **Testing only on people who sit still.** With the eyes on one dot and the head turning by up to 35 degrees the estimate moved 240 px on average, 398 when the fit had not seen the head circle. No recording had shown it. Rule: every change is also scored with the head turned, after calibrating with it straight.
50. **Curved head terms in the screen model** (yaw squared, pitch squared, yaw times pitch). They helped on the one calibration that suggested them (282 to 221 px, leave-one-out) and did nothing for three other people (3.10 to 3.09 deg). The error comes from the networks, not from the formula.
51. **Giving the nose network half the vote without looking at turned heads.** Alone it is the worse one there (4.40 against 3.64 deg for the eyes, three unseen people) and the better one on people who sit still (mean 121 against 135 px). Taking it out costs the still ones more than it gives the others, so it can only go when a second network that sees the eyes alone replaces it.
52. **One strip across both eyes.** With the head turned the nose covers the far eye, and with it tilted back the strip shows nostrils. Rule: look at the crops of the worst frames before changing a network. Each eye now has its own crop, centred on its corners in the image and not on the head model, which drifts when the head tilts.
53. **Hoping that a better crop or another network fixes turned heads.** Three networks trained apart missed by the same amount in the same direction (correlation 0.70 to 0.84). The strip, the per-eye network, the nose network and the original ETH-XGaze face network all ended between 360 and 410 px on one user's turned head. Correcting the lens gained 6%. 300 steps with 920 of that user's own frames took it from 406 to 259 px on dots that were kept out.
54. **Training longer on one person.** 900 steps with half the episodes from the user were worse than 300 with a third (273 against 259 px, and 98 against 90 px with the head still). It learns the recording by heart. More kinds of recordings help, more steps do not.
55. **Reopening the live app after a test.** It takes over the cursor. Rule: start it only when the user asks, and close it when the test is over.
56. **Calibrating in one sitting position.** A user calibrated at 44 cm, leaned back to 76 cm, and the cursor sat 101 px too low on average. The same calibration with one dot also seen from there would have been 67 px off instead of 120. Rule: the calibration includes leaning back and forward.
57. **Trusting UI Automation alone to find buttons.** Windows Terminal reports no title bar buttons at all. Rule: where it finds nothing, ask the window with a hit test. Test on the user's real windows, because fakes always answer.
58. **Locking the cursor once a fixation has settled.** It stops the slow sinking while staring and halves the jitter, but it also swallows small real eye movements: 102 to 117 px over 16 people. What ships only refuses to creep downwards after 2 s, because drooping lids are read as looking lower: 103 px, and a sink of 10 px/s ends 13 px off after 6 s and not 48.
59. **An open mouth as a switch for dictation.** It counted as open from a lip gap of 9% of the mouth width and went off twice in one evening while the user was busy with something else. Removed with everything behind it at the user's request. Rule: nothing starts by itself that takes over the microphone or the keyboard.
60. **Throwing away blinks shorter than 0.10 s to avoid accidental clicks.** 59% of natural blinks are that short, one short blink voided the whole gesture, and users had to blink hard and slowly. Recognised natural double blinks went from 44 to 91% by looking for the dip and rise of the lids. Rule: score a click rule on what it misses as well as on false clicks.
61. **Buying fewer accidental clicks with tighter blink timing or depth.** A pause of 0.25 s instead of 0.35 lost 5 to 9 points of real double blinks for 3 to 7 fewer false ones an hour; more depth lost 19. Asking whether the eyes had rested first took 40 to 32 an hour; the price is that a click needs 0.4 s of looking first.
62. **Testing double blinks that were put together from single ones.** They opened the eye fully in between, and 91% were found. One user's real ones hardly open it (shut, up to a third or two thirds, shut again): 6 of 16. Rule: record the real gesture on cue before tuning on a stand-in.
63. **One reference for "open" shared with the test for looking down.** It starts over when the lids seem to have settled lower, which is exactly what happens between two quick blinks, and the second one was lost.
64. **Forgetting earlier calibrations.** Calibrated in the usual seat, 70 cm away, the same user was off by 213 px at 37 cm. The dots of one seat cannot tell camera tilt, height and head pitch apart. With the dots of other seats kept from before it is 76 to 84 px, and dots of the new calibration can then be trusted more (2.5 cm instead of 4), which halves the squeeze towards the middle of the screen.
65. **Testing memory only within one recording.** There, counting old dots nearly half as much as new ones looked best. On a recording of the same user from another day and light it pushed the cursor 17 px down (39 px with the general network), because every sitting has a small offset of its own. Counted a ninth as much, the push is 5 px and the other seats keep nearly all of the gain (115 against 114 px). A separate offset per sitting in the fit did no better. Rule: whatever is learned from a user is tested on another sitting.
66. **Searching settings for the personal network.** Twelve combinations of learning rate, steps and share of own frames ended between 125 and 130 px, five seeds of the best between 123 and 126. The second recording, with three ways of sitting, was what helped (181 to 123 px on dots kept out, and 69 to 53 px sitting still on another day). Rule: spend the evening on recording, not on settings.
67. **Measuring the calibration error in one posture.** It said 67 px, but the user was still leaning in at 33 cm from the step before. Seen from 68 cm the same model was 76 px too low, and from 33 cm 45 px too high. One dot in the middle while leaning does not show that. Rule: dots and test dots in every way of sitting. A correction that fades between seats brought dots left out of that same calibration to 47 px low and 31 px high (17 and 24 without the moving dot, during which the user drifted from 49 to 70 cm; it is now recorded in one posture). With 9 dots per seat, the slouched seat of another recording went from 95 to 64 px.
68. **Judging calibration data by how well it predicts the other dots of the same minute.** By that measure the moving dot looked harmful for 11 of 16 people, and dropping it for them made the next half hour worse (129 to 143 px on average, at every threshold tried). Dots of one minute agree with each other, not with later. Rule: what goes into the calibration is judged on recordings made afterwards.
69. **Asking the camera for 1080p, again.** Same recordings at both sizes: 51 against 48 px sitting still, 325 against 325 with the head turning, 87 against 84 at night. See 13.
70. **A correction that is local on the screen, not only per seat.** The lower part of the screen read 79 px too low in one calibration. Letting the misses of nearby dots count more did not change that, and made everything else worse at every width tried (73 to 75-82 px, and 59 to 60-67 in another recording). Nine dots per seat are too few for it.
71. **Asking for postures nobody takes.** Close, middle and all the way back were made up; the user sits against the chair or crouches forward, and moves the chair. Test dots right after the head circle were seen with the head still turned (194 px), and the first dot after a text was not looked at yet (790 px). Rule: ask how the user really sits, test before the head circle, and throw the first dot away.
72. **Never asking what the lids do while the eyes rest.** The user noticed it: eyes on one word, lids opened wide, and the cursor rises. Frames around blinks show it too: 10% less open puts the estimate 72 px lower, half shut 187 px. The network learned that high lids mean looking up. Training on half-shut frames and on pictures whose lids were moved artificially, with the iris left alone, cut that to 34 and 87 px. Alone it cost accuracy on another day (44 against 40 px); the average of the weights of the old and the lid-proof network kept both (30% less open: 48 px instead of 133). Bright pages narrow the lids, so they pulled the cursor down as well.
73. **Training only one of the two networks on the user.** The strip network stayed general and was off by 108 px alone, but its misses had little to do with those of the eye network (correlation 0.15 to 0.26). Trained on the same recordings it is at 72 px, and the pair at 62 instead of 69; on another day 41 instead of 48. Copies of one network trained from other seeds agree to 0.97 and add nothing. Rule: look for networks that miss differently before looking for better ones.
74. **Timing or testing next to a training run.** Two programs on the GPU at once made both several times slower, and it looked like a bug in the training. Rule: one queue.
75. **A third network of another design.** ConvNeXt on the same eye pictures, alone 79 px. With the pair 62 to 63 px in every mix, the pair without it 61. Its vertical misses are the others' (0.84 and 0.66): three designs read the same thing out of the same picture, so what is left is not the network's fault.
76. **More dots from the same sitting.** The strip network trained on 10, 20 and 40 of the user's dots: 87, 76 and 72 px alone, 68, 61.5 and 61 in the pair. Training it more than twice as long gave 1 px. About 60 px at 70 cm and 41 px at 48 cm are both close to 0.8 degrees, better than the 1 degree of the best published webcam result found. Rule: the rest has to come from choosing among things on the screen, not from the gaze.
77. **Measuring a blink against the wide open eye.** The practice was done looking at the middle of the screen and learned blinks that drop the lids by 55% of wide open. At the bottom edge they are down to 65% before the blink, so it could not count: none recognised, and the user had to look at the camera to click. Measured against the moment before it is 89%, with fewer accidental clicks than before (32 an hour instead of 34). Rule: test every gesture at the edges of the screen, where the buttons are.
78. **Taking the lids' way down in a glance for the start of a blink.** A blink made half a second after looking down was swallowed by it. Lids that come to rest without shutting end the dip. At 20 pictures a second the eye opening between two blinks shows as a trace of 2 to 7%, so a long closure with such a trace is two.
79. **Dropping outlined buttons when the estimate crosses the edge of the screen.** It hits exactly the controls at the edges, and they need the most tries. The point is now kept on the screen before it reaches the picker.
80. **Asking Chrome once what lies at a point.** It answers with a guess and corrects it a moment later. The first answer named the control at 13% of the points that had one, the second at 62%. So most buttons on web pages were never outlined, and the check right before the click refused all four clicks of a 24 second test. A page lists its clickable things in 50 to 150 ms, and a button found earlier can be asked itself where it is. Rule: test the button search in a real browser, not only with made up buttons.
81. **Running as a background program.** Windows slows those down when nobody touches the laptop: 15 times for a simple loop, and a training run stood still for 20 minutes and looked like a broken driver. Iris and the lab scripts now opt out. Rule: when everything is slow, time a plain loop first.
82. **Replacing a personal network with the one trained last.** Trained with one more sitting, the pair was 3 px better on sittings it had never seen, which may be chance, and worse on one of them. The average of the weights of old and new was 5.6 px better, and with two new ones from different starts 6.6 px (95%: 2.5 to 11.6). Copies trained on the same pictures alone gave 1.6. Rule: blend, and give every part of the blend something different to learn from.
83. **Giving calibration dots more time.** From 0.25 to 0.9 s per dot the error goes from 66 to 61 px, so 0.7 s is enough. In use it is the other way round: the estimate is 90 px off after 0.25 s of looking and 61 after 0.9 s.
84. **Training four people per step at once on a laptop that is in use.** It took 6 GB and was shut down for lack of memory. One person after the other, with the gradients added up, is the same step with a quarter of the graphics memory.
85. **Judging a window drawn outside the screen.** Windows paints such a window only now and then, so the picture showed old rectangles behind new buttons, a bug that did not exist. Rule: to look at a window without showing it, put it on the screen with opacity 0, behind everything and open to clicks; it is then painted as usual.
86. **Widening the lids artificially to teach wide open eyes.** A user staring at the bottom of the screen had the lids 60% wider than usual there, and the cursor was 223 to 245 px too high. Training had only seen them 20% wider. Moving them up to 70% wider by warping the picture made it worse on a sitting no network had seen (182 against 133 px, now too low). Half of 36 real dots looked at with wide open eyes brought the other half to 116 px. Rule: record what goes wrong, warping only covers small changes.
87. **Correcting the height by how wide the lids are.** Four constants took wide open eyes from 133 to 89 px, even in a seat they were not fitted on, and it looked solved. In another sitting the same constants would have pushed dots at the top about 200 px the wrong way, and the calibration of a crouching user went from 72 to 100 px. Rule: a correction counts once it works in another sitting, another seat is not enough.
88. **Calibration and test from the same sitting in every training step.** Nothing ever told the networks that a shift between sittings is wrong: with the eyes at the same place in the picture they read one evening 3 degrees higher than the afternoon. Steps that calibrate on one sitting and ask about another brought that from 202 to 165 px on a sitting left out, and from 187 to 116 px once half of it was known.
89. **Learning refresh dots like clicks, whatever they say.** With a few hundred old dots in the fit, five new ones move it too little: 121 px left of 214. When they are all off the same way by more than 90 px they now start a new sitting with the old dots as memory: 44 px. Within one sitting the old way stays better (86 against 93 px).
90. **Simulating the refresh without the memory the app has.** It promised 111 px where the real calibration gave 146. Rule: replay what the app really holds.
