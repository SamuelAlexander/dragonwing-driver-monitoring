# The AI-generated clips: marks, written before any purchase (26 Dec 2026)

Two AI-generated clips of 6 s, painted over our own plain layouts (`scripts/paint/sleepy.py`, `phone.py`): a made-up woman falls asleep at the wheel for 2.7 s, a made-up man looks down at a phone for 3.6 s.
Both are staged. They show how the app works and never count toward an accuracy number. The app, its models and its shipped limits stay as they are; nothing is tuned to these clips.

**Calibration.** The app needs 10 s of a driver who looks ahead before it judges anything. A clip starts at its event, so its own first second is played forward and back for 10 s in front of it (`scripts/paint/prepare.py`). The README says so.

## Free gate: the layout has to pass before anything is bought
The same scene with a plain rendered skin, through the app on the IQ-9075.
- **G1** `sleepy`: a single alert, microsleep. **G2** `phone`: a single alert, distraction ("Eyes on the road").

## The painted clips
| # | Mark | Judge |
|---|---|---|
| M1 | `sleepy` on the IQ-9075, in IMSDK: a single alert, microsleep | the app, one scoring run, every frame has to arrive |
| M2 | `phone` on the IQ-9075: a single alert, distraction | the same |
| M3 | Each alert comes within 0.4 s of its limit (1.5 s of closed eyes, 3.0 s of head away), counted from the start read by eye off the frames and written down before the app runs | the app's time against the frames |
| M4 | The face is found in at least 95 % of the frames of each clip | the app's CSV |
| M5 | The same driver from start to end, nobody else, no extra or merged limb, no readable word or brand | a fresh agent that sees only the clip, and a second check of every frame; both have to agree |
| M6 | The inside of the car moves 3 px or less | tracked points outside the driver and the windows |

Reported, but no mark: how often YOLOX finds the phone. Then I look at it myself and decide whether it looks real.

**What ends it:** a clip that passes its marks, or its second take whatever that shows. A second take is made only if M1, M2 or M5 fails on that clip.

## Free gate, 26 Dec 2026
**G1 passes:** the only alert is microsleep, 3.62 s into the clip; the lids are shut from 2.2 s (404 of 404 frames).
**G2, first layout: fails.** "Eyes on the road" comes at 4.54 s as it should, but also an "eyes not visible" notice at 2.50 s: the figure's thick drawn lashes read as sunglasses once the head is down. The layout is changed (no drawn lashes on him, the head goes down a little faster, more of the phone in view), the app is not.
**G2, second layout: passes.** The only alert is distraction, 4.42 s into the clip; the head is down from 1.45 s (404 of 404 frames).

## Sleepy, take 1 (AI-generated, HappyWan 720p)
Read by eye off the frames before the app ran: both lids are shut from frame 48 (2.00 s); the first opening shows at frame 113 (4.71 s). So the alert is due at 3.50 s, give or take 0.4 s.
- **M1 passes:** a single alert, microsleep, in one scoring run on the IQ-9075, all 404 frames (`board/sleepy.log`).
- **M3 passes:** it comes at frame 85, 3.54 s into the clip, 1.54 s after the lids are shut.
- **M4 passes:** face found in 144 of 144 frames.
- **M6 passes:** see `board/sleepy_steady.txt`, under 1 px. A first try with tracked points gave 17 px: the points slid along dark, plain seats. Comparing patches of the car with themselves replaced it, after this take was seen.

## Phone, take 1 (AI-generated, HappyWan 720p)
Read by eye off the frames before the app ran: the head starts to sink at frame 26 (1.08 s) and is clearly down on the phone from frame 31 (1.29 s); it starts to rise at frame 124 (5.17 s). So the alert is due at 4.29 s, give or take 0.4 s.
**Calibration, also decided before the run:** the phone comes into view at frame 3 (0.13 s). Only frames 0 to 2 are played back and forth in front (`prepare.py ... 0.125`), so the 10 s before the clip add no phone time that never happened.
- **M2 passes:** a single alert, distraction ("Eyes on the road"), in one scoring run on the IQ-9075, all 396 frames.
- **M3 passes:** it comes at frame 102, 4.25 s into the clip, 2.96 s after the head is clearly down (the app counts from frame 30).
- The board stamps the first frame of a file 0.083 s, so its times are two frames later than the clip's own. Times here are counted in the clip's frames; the raw logs keep the board's stamps.
- **M4 passes:** face found in 144 of 144 frames.
- **M6 passes:** 1.71 px at worst.
- No mark: YOLOX finds the phone in 140 of the 141 frames that show it. It is in view for under 6 s, so the "Phone use" alert (10 s within 30 s) rightly stays quiet.

## M5, both clips: passes
A fresh agent that saw only the two clips passes both (its own certainty: 93 % for sleepy, 85 % for phone), and so does a second check of all 288 frames: the same driver throughout, nobody else, no extra or merged limb, nothing readable.
**What it noticed.** Sleepy: her belt gets darker and lighter in step with the passing trees while the sweater barely changes; the trees come at a regular beat; the wide stare at 4.9 s looks acted. Phone: two fingertips stick out past the phone's edge, his little finger is never clearly seen, the phone comes up very fast. Both: no road vibration, tiny marks on the side window that look like text and can't be read.

**All six marks pass on the first take of each clip, so no second take.**

## My own look, 26 Dec 2026, late evening
**Sleepy: approved.** The falling asleep looks real enough.
**Phone, take 1: rejected.** His head tilts down, but he isn't looking at his phone. The marks above missed it: none of them asked where he looks. Take 1 is not used anywhere, and its logs are not in this repository.

## Phone, take 2: marks, written before the layout is changed and before anything is bought
M2 to M6 stay as they are, each judged again on the new clip. New:

| # | Mark | Judge |
|---|---|---|
| G3 | In the layout, the line from the eyes along the gaze hits the phone's screen in every frame of the glance (head down to head up), and the screen faces him | computed in the layout, before buying |
| G2 | Again on the new layout with rendered skin: a single alert, distraction | the app on the IQ-9075 |
| M7 | Asked only "what is he looking at?", with nothing else said, a fresh agent that sees only the clip answers the phone | the fresh agent |

**There is no third take.** If take 2 fails a mark, the film shows the sleepy driver only.

## Phone, take 2: the layout, 26 Dec 2026
**Why take 1 looked past the phone:** the layout sent his gaze 14 degrees to his right while the phone sat about 42 degrees to his right, and the phone leaned the wrong way, so its screen faced his stomach.
Now the phone is low in front of him, straight below his face. Each eye aims at a point on the screen and moves along its lines (`scripts/paint/phone.py`).
**G3 passes** (`scripts/paint/gaze.py`, 90 frames from 1.45 to 5.2 s): all 180 lines of sight land on the screen, at most 18 mm to the side (its edge is at 34) and 30 mm up or down (74). The screen is at most 14 degrees off square to his line of sight.
**G2, first try (the phone 15 mm lower): passes** with a single alert, distraction, 4.46 s into the clip, but YOLOX never called the grey block a phone (0 of 144 frames; 97 in take 1's layout), because the hand was mostly out of the picture.
No mark asks for it, but the film shows the phone box, so the layout was changed before any money: the phone 15 mm higher, less tilted, the hand across its lower half. The app is untouched. Six positions were compared on single frames with YOLOX on the Mac.
**G2, the layout that is bought: passes** (27 Dec, IQ-9075, all 396 frames): the only alert is distraction, 4.42 s into the clip; the head is down from 1.45 s. YOLOX finds the phone in 74 of 144 frames. **G3 passes** on it too: 180 of 180 lines of sight on the screen, at most 21 degrees off square.

## Phone, take 2 (AI-generated, HappyWan 720p, 27 Dec 2026)
Read by eye off the frames before the app ran: the lids start to drop at frame 25, the head starts to sink at frame 27 (1.13 s) and is clearly down on the phone from frame 32 (1.33 s); it starts to rise at frame 125 (5.21 s). So the alert is due at 4.33 s, give or take 0.4 s.
**Calibration, also decided before the run:** frames 0 to 9 are played back and forth in front (`prepare.py ... 0.4`). He blinks at frame 12, and the phone comes into view at frame 19 (0.79 s).
- **M2 passes:** a single alert, distraction ("Eyes on the road"), in one scoring run on the IQ-9075, all 396 frames (`board/phone2.log`).
- **M3 passes:** it comes at frame 103, 4.29 s into the clip, 2.96 s after the head is clearly down.
- **M4 passes:** face found in 144 of 144 frames.
- **M5 passes:** Gemini 4 Neon, which saw only the clip, passes all four parts (its own certainty: 92 to 99 %, `phone2-M5.txt`), and so does a second check of every frame. It noticed: no road vibration, trees at a regular beat, a stiff hand, a very still head.
- **M6 FAILS:** 5.78 px at worst where 3 px was allowed (`board/phone2_steady.txt`). All four patches move together, almost only up and down (from about -5 to +2 px, by phase correlation and by template matching), so the whole picture bobs and nothing inside the car shifts against the rest. Take 1 moved 1.71 px.
- **M7 passes:** asked only "What is he looking at?", Gemini 4 Neon answers "his smartphone", from second 1 to 5 (`phone2-M7.txt`).
- No mark: YOLOX finds the phone in 123 of the 125 frames that show it.

**Six of seven pass, M6 fails, so take 2 fails as written.** By the rule set before buying, the film shows the sleepy driver only. No third take.

**Decision, 27 Dec 2026:** I had a film with this clip and one without, and picked the one with it, against the rule above. M6 stays failed, and the README says so.
