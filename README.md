# Is the driver still driving? A driver monitor on Qualcomm IMSDK

It times closed eyes, a turned head and a phone in view. On 11 real drivers, its eye model matched the hand labels on 98.8% of frames.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** Qualcomm IMSDK 2.1 in Docker, Python, MQTT  
**Models:** [Lightweight-Face-Detection](https://aihub.qualcomm.com/models/face_det_lite), [Facial-Landmark-Detection](https://aihub.qualcomm.com/models/facemap_3dmm), [FaceAttribNet](https://aihub.qualcomm.com/models/face_attrib_net) and YOLOX, all 8-bit from Qualcomm's IMSDK samples, no training  
**Difficulty:** Intermediate  
**Time:** About 1 hour for Steps 1 to 4, most of it downloads  
**No board yet?** Step 1 replays my board run on any computer with Python 3  
**Repository:** https://github.com/SamuelAlexander/dragonwing-driver-monitoring

![A woman drives. Her eyes close, the box round her face turns amber and counts, and at 1.5 seconds it turns red: Microsleep. A message goes out over MQTT, and she wakes up. Then a man looks down at the phone in his hand. After 3 seconds the box turns red: Eyes on the road](images/hero.gif)

*The app at work on the IQ-9075: every box, timer, alert and message is its own output on these two clips, drawn here from its log, with the clock set to the start of each clip. The clips themselves are AI-generated. They show how the app works; they aren't a test result. The second alert comes from his lowered head, away from the road for 3 seconds, not from the phone.*

A car can notice that you left your lane. It's harder to notice that your eyes have been closed for a second and a half, and at highway speed that is a long way to drive blind.

## The problem

Everybody blinks, and everybody glances at a mirror. So a driver monitor can't warn on a single frame. It has to answer a slower question: **how long has this been going on?**

Euro NCAP, which rates new cars in Europe, publishes numbers for that. Its [Driver Engagement protocol](https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf) says when a car has to warn: a glance away of 3 to 4 s, eyes closed for 1 to 2 s, a phone that keeps pulling the eyes down. I built the timers around those limits, with four small models on the NPU to feed them.

It works, up to a point. On real drivers it caught 30 of 68 acted microsleeps with the limits it ships with, and [the results](#does-it-work) show where the others went. **This is a demo to learn from, not a safety device.**

## How it works

![The system at a glance, in three panels of one card per step with where it runs. Left, the input: a recorded drive, an H.264 MP4 from the face camera. Middle, the Dragonwing IQ-9075 in Qualcomm IMSDK: Decode (v4l2h264dec, on the video codec), then beside the video's own path Find the face (face_det_lite on the NPU, with qtimetamux putting its box on the frame), which fans out to three models on the NPU at once: Landmarks and head pose (facemap_3dmm on the face crop), Eyes and sunglasses (face_attrib_net on the face crop) and Phone (YOLOX on the whole frame). All three feed driver_state.py, tagged as your code, which joins their outputs by timestamp and times head, eyes and phone, its rule written in amber and red: away, closed or phone, the timer runs, then at its limit, an alert. A red arrow takes the alerts out; the video rejoins at Overlay (qtivcomposer blends hud.py's layer onto the frame, GPU) and Encode (v4l2h264enc, to MP4). Right, three of the app's five alerts, sent over MQTT and drawn on the video, as solid red cards, each a crop of a DMD driver as the app fires it, its banner word and its limit: Eyes on the road, head away 3.0 s; Microsleep, eyes closed 1.5 s; Phone use, 10 s within 30 s. Under them the output, the annotated MP4 with the overlay and banners drawn in, shows a driver with the azure face box, framed in green: All clear](images/how-it-works.png)

*The same diagram [for a narrow screen](images/how-it-works-phone.png).*

Each frame passes through four models. The first finds the face, and the next two look only at that crop:

![The camera picture tilts back and the face lifts out of it with 68 blue landmark dots. A small square crop lifts out of that, and a bar fills to 0.99: eyes closed, where 0.50 is needed](images/three-models.gif)

*The models' own output from the board, for a frame of the first clip. The fourth model, YOLOX, looks for a phone in the whole picture.*

A score says nothing about time, so that part is plain Python, in `scripts/driver_state.py`:

![The eye score jumps from open to closed at 2 seconds. An amber band grows while the timer counts, and at 1.5 seconds it turns red: Microsleep](images/eye-timer.gif)

*The app's own score and timer. In this clip the alert came 1.54 s after the lids were shut, counted off the frames before the app ran.*

| Alert | Fires after | Euro NCAP, Driver Engagement v1.2 |
|---|---|---|
| Eyes on the road | head away from the road, or no face found, for 3.0 s | 3 to 4 s, section 1.2.1 |
| Microsleep | eyes closed 1.5 s, head level | 1 to 2 s, section 1.3.3 |
| Sleep | eyes closed 3.0 s | 3 s or more, section 1.3.4 |
| Driver unresponsive | eyes closed 6.0 s, or still away 3.0 s after a distraction alert | section 1.3.5 |
| Phone use | phone in view 10 s within 30 s | no number for a phone, so I took the one for short glances, section 1.2.2 |

A notice, "Eyes not visible", comes up when the app sees sunglasses for 1 s. It then goes on with the head and the phone only.

Euro NCAP's test procedure, SD 202 v1.2, uses the same times for a glance, a microsleep and sleep (section 1.1). Three limits are my own choice: that 1 s, so a few wrong frames don't count as sunglasses; how far a head has to turn (25° sideways, 20° up or down); and the 8° of nod past which closed eyes no longer count. The reasons are in [docs/thresholds.md](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/main/docs/thresholds.md).

## Step 1: replay a run on your own computer

The rules need no board and no packages. This feeds what the models saw on my board, frame by frame, through the timers:

```bash
git clone https://github.com/SamuelAlexander/dragonwing-driver-monitoring.git
cd dragonwing-driver-monitoring
python3 scripts/replay.py samples/sleepy_frames.csv events.jsonl
```

```
neutral pose (pitch, yaw): (5.3, 10.6)
   14.46 s  microsleep
1 alerts -> events.jsonl
```

Why 14.46 s, in a clip where she falls asleep after two? The app spends its first 10 s learning how this driver sits when looking at the road. The AI-generated clips last only 6 s, so I play the calm start of each back and forth first. The clocks in the GIFs leave those seconds out.

Now make the app less patient:

```bash
python3 scripts/replay.py samples/sleepy_frames.csv events.jsonl --set microsleep_s=1.0
```

The alert moves to 13.96 s. `--set` takes any field of `Config` in `scripts/driver_state.py`. `samples/phone_frames.csv`, the man with the phone, gives `distraction` at 14.88 s: his head was down for 3 s. The phone alone would need 10 s in view.

![The app's own picture of the man with the phone: a red box round his face, an amber box round the phone, and the banner Eyes on the road. In the panel, the head-away bar is full at 3.3 of 3.0 s, while the phone bar stands at 4 of 10 s](results/visuals/app-phone.jpg)

*The board's picture at 15.2 s. The head timer is full, the phone timer isn't.*

## Step 2: set up the board

Flash and set up the board with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device) if you haven't yet. You need about 6 GB of free disk: the container takes 4.0 GB and Qualcomm's sample models 0.78 GB.

![The Dragonwing IQ-9075 evaluation kit, a blue box with a clear lid, switched on, on a wooden desk](images/board.jpg)

Then, on the board:

1. Install Docker and the MQTT broker:

   ```bash
   sudo apt update && sudo apt install docker.io qcom-fastrpc1 mosquitto mosquitto-clients git curl
   sudo usermod -aG docker $USER    # log in again to apply
   ```

2. Add Qualcomm's device and environment files for the IQ-9075, which tell Docker what the container may use (NPU, GPU, video codec). They come from [Qualcomm's Docker page for this version](https://imsdkdocs.qualcomm.com/archives/2.0.0/advanced/docker). The server limits how fast you can download (HTTP 429): `--retry 5` tries five more times, and `-f` stops curl from saving the error page as the file. If a line still ends with error 429, wait a few minutes and run it again.

   ```bash
   sudo mkdir -p /etc/cdi /etc/docker/env
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
   ```

3. Get Qualcomm's sample models and labels. All four models are in there, already quantized:

   ```bash
   curl -L -O https://raw.githubusercontent.com/qualcomm/sample-apps-for-qualcomm-linux/refs/heads/main/qualcomm-linux/scripts/download_artifacts_2.x.sh
   chmod +x download_artifacts_2.x.sh && ./download_artifacts_2.x.sh
   ```

   > **Gotcha:** run it as yourself, not with `sudo` as Qualcomm's docs say. With `sudo` the files land in `/root/Downloads`, where nothing looks for them.

4. Get this repository and the three arrays that turn a model's output into landmarks (212 KB), then start the container. The first start downloads the container image, 4 GB on disk:

   ```bash
   git clone https://github.com/SamuelAlexander/dragonwing-driver-monitoring.git ~/projects/dragonwing-driver-monitoring
   cd ~/projects/dragonwing-driver-monitoring
   mkdir -p models/3dmm
   for f in meanFace shapeBasis blendShape; do
     curl -fL -o models/3dmm/$f.npy https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/facemap_3dmm/v1/$f.npy
   done
   ./scripts/start_container.sh
   ```

You should see `started dms21`. After a reboot, `docker start dms21` brings it back. The script pins IMSDK 2.1.0, the image I tested. The `latest` tag moved to 2.2.0 on 23 December 2026, and I haven't run this app on it.

## Step 3: run it on the NPU

```bash
docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_app.py samples/sleepy.mp4 results/sleepy
```

GStreamer prints a page of warnings. Between them you should see:

```
   14.46 s  ALERT microsleep
samples/sleepy.mp4: 404 frames, 4.77 s, 84.7 FPS end to end (governor schedutil), overlay render 2.6 ms/frame, 1 alerts -> results/sleepy/sleepy.mp4
```

![The app's own picture: a red box round the woman's face, dots on her closed lids, a red Microsleep banner, and a panel where the eyes-closed bar is full at 2.0 of 1.5 s](results/visuals/app-microsleep.jpg)

*What the board writes, at 14.9 s. Python draws only the overlay, and the GPU blends it onto the video.*

In `results/sleepy/` you get this video, one row per frame in `sleepy_frames.csv` (the file you replayed in Step 1) and the alerts in `sleepy_events.jsonl`.

## Step 4: send the alert somewhere

A banner in a file wakes nobody. With `--mqtt` each alert also goes out as a message. Listen in from a second terminal on the board:

```bash
mosquitto_sub -h 127.0.0.1 -t 'driver/#' -v
```

```bash
docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_app.py samples/phone.mp4 results/phone --mqtt 127.0.0.1
```

```
driver/alert {"t": 14.875, "alert": "distraction", "text": "Eyes on the road"}
```

That is all that leaves the app: a time, a kind and a text, never a picture. A dashboard, a seat motor or a buzzer can subscribe to it.

## Step 5: try it on yourself

Sit down in front of a phone held sideways, **not in a moving car**. Look ahead for the first 10 s, then turn your head to the side for four, or close your eyes for two with your head level. On your computer, convert the recording (this needs `ffmpeg`) and copy it over, with your board's user name and address in the second line:

```bash
scripts/prep_take.sh my_face.mov my_face.mp4
BOARD=ubuntu@192.168.1.50
scp my_face.mp4 $BOARD:projects/dragonwing-driver-monitoring/samples/
```

Then, on the board:

```bash
docker exec -w /home/qimsdk/dms dms21 python3 scripts/dms_app.py samples/my_face.mp4 results/my_face
```

The video with the overlay is `results/my_face/my_face.mp4`.

> **Gotcha:** if you skip `prep_take.sh` and the app stops with "Your GStreamer installation is missing a plug-in" or "not-linked", the file is the reason. You don't need to install anything. The hardware decoder takes 8-bit 4:2:0 H.264 only, and most phones record HEVC, HDR or 10-bit.

This is what a real driver looks like to the app, acting drowsy in a real car:

![A driver with glasses closes her eyes. A strip under the video shows the eye score jump to closed and the timer climb until the band turns red: Microsleep](media/dmd/v4-drowsy.gif)

*Footage: [Driver Monitoring Dataset (DMD)](https://dmd.vicomtech.org/), Vicomtech. Each short amber band is a blink: the timer starts, and nothing happens.*

## Does it work?

The two AI-generated clips count toward no number here. The phone clip also missed a mark I had set before I made it: the picture bobs by up to 5.78 px, and my limit was 3 px. I use it anyway, as a demo ([all the marks](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/main/results/paint/marks.md)). The evidence is DMD, Vicomtech's [Driver Monitoring Dataset](https://dmd.vicomtech.org/): real people in a real car, driving, parked or acting drowsy, labeled by hand. I ran 38 sessions from 14 drivers through the app on the board. Two of them came without labels, and two more, each with a driver of its own, were for tuning. The numbers below come from the other 12 drivers: 34 sessions, 2 h 39 min.

![Nine DMD drivers in a 3 by 3 grid, each with the app's face box and eye outlines. The seven driving normally keep blue boxes that turn amber while a glance away is timed; one of them looks away long enough for a red box and an Eyes on the road alert, and another briefly gets an amber phone box. The two on a phone call have amber phone boxes while the phone timer runs, then a red Phone use alert](media/dmd/v3-drivers.gif)

*Nine of them, with the app's own boxes. Footage: DMD, Vicomtech.*

### Reading the eyes: good, with an outlier

Eleven of the 12 drivers have eye labels. FaceAttribNet agrees with them on 98.8% of 57,397 frames, and finds 92.3% of the frames where the eyes are closed. The average hides a spread:

![Dot chart with one row per DMD drowsiness session: accuracy sits between 0.94 and 1.0 on every row, while recall of closed eyes ranges from 1.0 down to 0.51 for driver gZ-37](results/visuals/dmd-eyes-per-driver.png)

*Each row is a drowsiness session; the two marked "dev" are the tuning drivers. For driver gZ-37, about half the closed-eye frames read as open.*

![A DMD driver closing his eyes: on the left the face with 68 landmarks and the head-pose arrow, on the right the 128 by 128 crop FaceAttribNet receives and its two scores. Eyes closed jumps past the 0.5 line each time they shut. Sunglasses stays low but jumps now and then, though he wears none](media/dmd/v2-model.gif)

*Left, the face with its landmarks. Right, the 128 x 128 crop the model gets, and its scores. Footage: DMD, Vicomtech.*

> **Gotcha:** in the model file Qualcomm ships, index 1 of the eye pair means closed, while Qualcomm's own `qfr` code reads it as open. If you swap the model, check it on a blink of your own.

### Raising the alert: about half the time

An event counts when the labels say it lasted at least as long as the limit. It is caught when the right alert fires before it ends, or up to half a second later (1 s for a phone):

![Bar chart of labeled events that fired their alert: microsleep 30 of 68 with the shipped thresholds and 38 of 68 tuned, distraction 24 of 63, phone use 38 of 78](results/visuals/dmd-alerts.png)

| Alert | Caught, as shipped | Caught, tuned | Median time from the labeled start |
|---|---|---|---|
| Microsleep | 30 of 68 | 38 of 68 | 1.44 s |
| Eyes on the road | 24 of 63 | 24 of 63 | 3.25 s |
| Phone use | 38 of 78 | 38 of 78 | 11.4 s |

"Tuned" is three small changes I chose on the two tuning drivers: a 0.2 s grace when the eyes flicker open, 3 s instead of 1 s of sunglasses before the eye signals switch off, and more room for a head tipped back (20°). The app ships with the untuned values. I wanted to confirm the others on my own footage, and never filmed any. The DMD clips on this page use the tuned ones.

The times are for the events it caught. Microsleep comes in under 1.5 s because the app often sees the eyes shut before the label starts. The misses have three main causes:

- **Microsleep: the nod.** Looking down lowers the eyelids, and the model reads that as closed. So closed eyes count only with the head at most 8° below level. DMD's drivers act a microsleep by nodding forward, past that limit. After the rules, only 57% of the closed-eye frames still count, as shipped.
- **Eyes on the road: eyes without the head.** DMD labels where the eyes look, and this app watches where the head points. A sideways glance with the head still can't fire.
- **Phone use: hidden phones.** YOLOX finds a phone in 59% of the frames labeled as texting or a call, and almost never in those labeled as normal driving (precision 0.995). In the lap it is mostly out of view. A passenger's phone would count too.

When the phone is in view, the timer does its job:

![A driver takes a phone call. The phone at her ear has an amber box, a bar fills up to 10 seconds, and the box turns red: Phone use](media/dmd/v5-phone.gif)

*The app's own timer. Footage: DMD, Vicomtech.*

### False alarms

In 1.9 hours of sessions where nobody acts drowsy, the app raised 12 microsleep alerts as shipped and 17 microsleep alerts tuned. DMD has no eye labels there, so I count them all as false. Of those 17, 16 came during texting or a call, or within 1.5 s of it. Eyes down at a phone and eyes closing look the same to this camera, so the 8° limit is a trade, shown here with the tuned values:

![Line chart of microsleep alerts caught against false microsleep alerts per hour as the downward head limit widens: 4° catches 42% at 2.1 per hour, 8° 57% at 8.8, 12° 73% at 10.9, 16° and 20° 82% at 14.0](results/visuals/dmd-pitch-gate.png)

*Allow a deeper nod and it catches more microsleeps, but more texting drivers get a microsleep alert too. At the same 8°, the app as shipped caught 30 of 68. This chart has 67 events where the table has 68: a closure right at the limit falls out when its length is measured a frame shorter.*

It also raised 45 distraction alerts, 22 of them in a single parked session. Frame by frame, her head really is turned, by a median of 29° to 58° in the 3 s before each alert, mostly while she talks on the phone. DMD still labels her eyes as on the road. Another five came in sessions without gaze labels, so I can't judge them.

An alert that nobody answers for 3 more seconds becomes "Driver unresponsive". That happened 24 times in the 34 sessions, 7 of them while DMD has the eyes on the road.

![Three short cases from DMD with the app's overlay and timeline: clear glasses scored as sunglasses until the eye signals switch off after 3 s; a driver whose head turns up to 48° while DMD labels her eyes on the road, so the alert counts as false; and a driver nodding into closed eyes below the 8° head limit, so no microsleep alert fires](media/dmd/v6-failures.gif)

*Three ways it goes wrong: clear glasses taken for sunglasses, a turned head with the eyes on the road, and a nod below the limit. Footage: DMD, Vicomtech.*

Bare eyes can fool it too, and that is the worst case I found. In a 6.8-minute session with a driver who wears no glasses, the model kept seeing sunglasses, and the app could judge the eyes in only 32% of the frames (55% tuned). The driver with the clear glasses comes next, at 40% (64% tuned). Over the 34 sessions, "Eyes not visible" came up 586 times. The app says so instead of guessing, but until it clears, it has only the head and the phone to go by.

### What I haven't measured

- Dark sunglasses on a real face, dusk and night
- How fast it warns on events timed the way Euro NCAP times them, with a real driver
- A live camera: the app reads recorded files

## How fast is it?

| What | Speed |
|---|---|
| The four models on the NPU, one after the other, default clock | **9.15 ms** in all |
| The same four on eight CPU threads | 86.26 ms in all |
| The whole app, 1080p file in, annotated MP4 out | **129.5 frames a second** |

A camera gives 30. In the app the models overlap, so it's faster than the 9.15 ms they take in turn. I pinned the CPU governor to `performance`. The model times are the average of 50 runs each, on random input and without the rest of the app. The app ran 3 times on a recording of me at a desk; the details are in [`results/bench/README.md`](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/main/results/bench/README.md).

Fast is no use if the NPU sees something else, so I ran the same 6-second clip on both:

![Two crops of the same video frame, the whole face and a zoom on the eyes, with the NPU's 68 landmarks as blue dots and the CPU's as white rings, mostly overlapping](results/visuals/npu-vs-cpu-landmarks.png)

*Blue dots: NPU. White rings: CPU. On average they are 5.1 px apart, on a face 211 to 297 px tall.*

![Line chart of the eye-closed score over 6 seconds from both backends, tracking each other closely, with shaded bands on the 11 frames where they fall on opposite sides of the 0.5 line](results/visuals/npu-vs-cpu-eye-timeline.png)

*The eye score agrees on 133 of 144 frames. All 11 disagreements sit between 0.30 and 0.74, close to the line, which is why the rules smooth the score before they time it.*

> **Gotcha:** IMSDK has no post-processor that hands you FaceAttribNet's scores. End that branch with `qtimltflite ! appsink` and decode the 552 numbers yourself, as `scripts/dms_frames.py` does.

## Make it yours

- **Other limits:** every field of `Config` in `scripts/driver_state.py`. Try them with `replay.py` first; no board needed.
- **Eyes that move without the head:** my [gaze guide](https://github.com/SamuelAlexander/dragonwing-gaze-attention) estimates where the eyes look. This one asks whether the driver is awake, watching the road and off the phone.
- **Night:** production driver monitors use an infrared camera with its own light. That is the first thing I would change.
- **A test of your own:** `scripts/make_cue_track.py` makes a spoken script with beeps for a **parked** car (it needs a Mac for the voice), `find_cues.py` finds the beeps in the recording, and `evaluate.py` scores every alert against the time you labeled. The first two need `ffmpeg`, `find_cues.py` also `numpy`. I built them for a test I haven't run.

## What's in here

```
scripts/dms_app.py        the app: four models, the rules, the overlay, MQTT
scripts/dms_frames.py     only the models, a CSV row per frame
scripts/driver_state.py   the rules and every limit
scripts/facemesh.py       265 model values to 68 landmarks and the head's angle
scripts/hud.py            the overlay
scripts/replay.py         the rules on a CSV, on any computer
scripts/dmd_results.sh    rebuilds the DMD numbers, given DMD and its labels
scripts/paint/            the plain Blender layouts under the AI-generated clips, and their checks
samples/                  both clips, and what the board saw in them
docs/thresholds.md        every limit, its Euro NCAP section and why I chose it
results/                  benchmarks, DMD results, the AI-generated clips' marks and logs
```

## Credits

- **Limits:** Euro NCAP, *Safe Driving: Driver Engagement Protocol* v1.2 and *Driver Monitoring Test Procedure, Technical Bulletin SD 202* v1.2, July 2026, https://www.euroncap.com. Restated with section numbers.
- **Models:** Qualcomm AI Hub (BSD-3-Clause), YOLOX (Apache-2.0), from Qualcomm's IMSDK samples, https://github.com/qualcomm/qimsdk.
- **Real drivers:** Driver Monitoring Dataset (DMD), Vicomtech, https://dmd.vicomtech.org/, CC BY-NC-ND 4.0, shown with Vicomtech's permission.
- **AI-generated clips:** a video model painted the drivers and the car over my own plain Blender layouts (`scripts/paint/`; the scene tool they use is not in this repository). Nobody in them is real.
- **Font:** Montserrat, SIL Open Font License 1.1 (`assets/fonts/OFL.txt`).

## License

Apache-2.0 for the code in this repository, except the landmark decoding in `scripts/facemesh.py`. I ported that from Qualcomm's AI Hub Models, and it stays under [BSD-3-Clause](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/main/LICENSES/BSD-3-Clause-Qualcomm-AI-Hub-Models.txt). The code license doesn't cover my photos, my logo or the two AI-generated clips; use the clips to follow the guide. Models, fonts, the DMD footage and the Euro NCAP documents keep their own terms. The scripts that draw this page's pictures need my own brand files, which aren't in the repo; none of the steps uses them.
