# Alert thresholds and where they come from

Sources, both read on 2026-12-09:

- **DE**: Euro NCAP, *Safe Driving: Driver Engagement Protocol*, version 1.2, July 2026
  (implementation January 2026).
  https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Safe_Driving_Driver_Engagement_v1_2_ebce03a443.pdf
- **SD 202**: Euro NCAP, *Driver Monitoring Test Procedure, Technical Bulletin SD 202*,
  version 1.2, July 2026. https://cdn.euroncap.com/cars/assets/SD_202_Driver_Monitoring_Test_Procedure_v1_2_d3420cb629.pdf

Euro NCAP rates cars, not driver monitors you build on a dev board. I use these documents
as the best public statement of when a production system is expected to warn. I haven't run
their test procedure. Where they give no number, the "This app" column says what I chose
and why. Figures are restated with section numbers; the documents are © Euro NCAP 2026.

## Alerts

| Signal | Euro NCAP says | Section | This app | Why |
|---|---|---|---|---|
| Long distraction | A single glance away from the forward road lasting between 3 and 4 s; the manufacturer declares the exact time inside that range | DE 1.2.1; SD 202 1.1 (ΔT_LGA) | **3.0 s** of head pose outside the forward-road cone | The earliest value allowed. Head pose only, so it covers the owl movement type (head turns) and not the lizard type (eyes only), see "What it can't see" |
| Short distraction (VATS) | Glances away adding up to 10 s within a 30 s window; other strategies are accepted | DE 1.2.2 | Not built | The phone rule already has the timer it would need |
| Phone use | A kind of short distraction where the repeated glances go to a phone (lap, knees, wheel, dashboard mount, held in view) | DE 1.2.3 | **10 s** of phone presence in the driver's zone within any **30 s** window | DE gives no phone-specific number, so I reuse the VATS figures from DE 1.2.2. Presence of a phone near the face or lap stands in for "gaze towards the phone" |
| Microsleep | A short eye closure of 1 to 2 s; the manufacturer declares the time inside that range | DE 1.3.3; SD 202 1.1 (ΔT_microsleep) | **1.5 s** of continuous eyes closed | Middle of the allowed range, to stay clear of long blinks |
| Sleep | Continued eye closure of 3 s or more | DE 1.3.4; SD 202 1.1 (ΔT_sleep "fixed to 3s") | **3.0 s** | Fixed by Euro NCAP |
| Unresponsive | Gaze not back on the road within 3 s after a distraction warning, or eyes closed for 6 s or more | DE 1.3.5 | **3.0 s** after a distraction alert; **6.0 s** eyes closed | Taken as written. It is the top escalation level |
| Drowsiness | A driver at KSS above 7 at the latest, "or an equivalent metric" | DE 1.3.2 | Not an alert | Euro NCAP gives no number a camera can measure directly. The app works out how far the mouth is open and the share of the last minute with the eyes closed (PERCLOS), and alerts on neither |

## Rules around the alerts

| Topic | Euro NCAP says | Section | This app |
|---|---|---|---|
| Alert priority | Microsleep and sleep warnings must be distinct from, and more urgent than, distraction and impairment warnings | DE 1.4.2 | Every alert is red and names itself; microsleep and sleep carry a higher level in the log than distraction and phone, and unresponsive, the highest, pulses on the overlay |
| Warning timing | A warning is issued "immediately" once the driver is classified | DE 1.4.1, 1.4.2 | The alert fires on the frame the timer crosses its threshold |
| Start-up | Up to 1 minute of driving is allowed before the system must be measuring | DE 1.1 | A 10 s calibration of the driver's neutral head pose fits inside that minute |
| Speed gate | Distraction and sleep warnings are required from 20 km/h; drowsiness from 50 km/h | DE 1.1 | Not applied: the board has no speed input |
| Sunglasses | Sunglasses below 15% transmittance: "inform if not functional", meaning the driver is told within 10 s that the system is not working | DE 1.1.1.2 and the note after it | When face_attrib_net reports sunglasses, eye-based alerts switch off and an "eyes not visible" notice shows within 10 s. Head pose and phone alerts keep running |
| Degraded system | A system whose eye tracking is unavailable but whose head tracking works is "degraded", not off | DE Definitions | The sunglasses state above is exactly this, and the overlay names it |
| Face mask | Must stay functional | DE 1.1.1.2 | Not tested |
| Talking | Must stay functional | DE 1.1.1.3 | Not tested on its own |

## Limits of my own

| Limit | Value | Why |
|---|---|---|
| Head level enough to trust closed eyes | at most **8°** above or below the driver's neutral pose | Looking down lowers the lids, and the eye model often reads that as closed: in 89% of the frames where I looked down to read at a desk ([bench notes](../results/bench/README.md)). Euro NCAP's (micro)sleep tests use a neutral head (SD 202 4.1.2). A wider limit catches more microsleeps and raises more false alerts; the README has the chart |
| Sunglasses seen before the eye signals switch off | **1 s** | A few wrong frames shouldn't count as sunglasses. On real drivers 1 s turned out short: 3 s is among the tuned values in the README |

## How Euro NCAP tests it, and what I did instead

SD 202 stages single events: 4.0 s of looking ahead (section 1.1), then
a glance away held for at most 5 s (4.1.1.1), a closure of at most 4 s for microsleep
(4.1.2.2) or at most 7 s for sleep (4.1.2.3), each with an accessory such as a cap, a
face mask or sunglasses. A warning for a long glance, a microsleep or sleep may come up to 0.2 s
off the declared time, one for short glances or a phone 2.0 s.

**I haven't run that test.** The results in this repository come from the Driver Monitoring
Dataset, whose drivers follow no such timing, so the README gives the median time from the
labeled start to the alert and makes no pass or fail claim. The tools for a timed test are
here if you want to run it in a parked car: `scripts/make_cue_track.py` with the scripts in
`scripts/takes/`, `scripts/find_cues.py` and `scripts/evaluate.py`, which uses the
tolerances above.

## What it can't see

Euro NCAP awards points per movement type and asks that every listed gaze location is
covered (DE 1.2.1, 1.2.2, 1.2.3). A head-pose system catches owl movements (head turns)
and body leans; it cannot see lizard movements, where only the eyes move. A gaze
model would fill that gap. The forward-road cone has no number in DE: its "direct driver's
line of sight" (±30° horizontally, 30° down, DE Definitions) describes where controls
must be visible, not where the road is. My cone is 25° to either side and 20° up or down from the driver's own
calibrated neutral pose. I chose these angles by hand and never tuned them.
