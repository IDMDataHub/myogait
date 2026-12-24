# Front and back views: `analyze_coronal`

```python
import myogait as mg

data = mg.extract("front_view.mp4", model="sapiens2-quick", flip_if_right=False)
r = mg.analyze_coronal(data, height_m=1.72)

r["step_width"]         # mean, sd, cv, left, right, asymmetry
r["double_support"]     # seconds and % of stride, per leading side
r["trunk_sway"]         # lean range (deg), shoulder excursion (cm)
r["pelvic_obliquity"]   # range (deg), contralateral drop per stance side
r["warnings"]           # read these first
```

Steps are detected automatically. To use hand-annotated events instead:

```python
events = {"left_hs": [{"time": 1.20}, ...], "left_to": [...],
          "right_hs": [...], "right_to": [...]}
r = mg.analyze_coronal(data, height_m=1.72, events=events)
```

## Accuracy

Reference: optical motion capture. Values are mean difference ± SD.

**Real videos, BioCV, 12 healthy adults, Sapiens2** (one walk per person and per
view):

| | Front view | Back view |
|---|---|---|
| Heel strike | +3 ± 10 ms, 96 % found | 0 ± 15 ms, 93 % found |
| Toe off | +4 ± 15 ms, all found | +2 ± 19 ms, 96 % found |
| Step width, per step | +0.7 ± 0.4 cm (r = 0.99) | 0.0 ± 0.5 cm (r = 0.99) |
| Stride time | +5 ± 16 ms | −1 ± 10 ms |
| Double support, % of stride | +0.1 ± 1.5 points, ICC 0.91 (95 % CI 0.66 to 0.98) | +0.8 ± 2.4 points, ICC 0.75 (0.48 to 0.90) |
| Trunk lean range | +0.2 ± 0.8° (r = 0.34) | +0.8 ± 0.6° (r = 0.78) |
| Pelvic obliquity range | −1.3 ± 2.6° (r = 0.49) | −1.9 ± 2.6° (r = 0.47) |

*Front view:* the method was fixed before these videos were processed. The
markers of six of these people had helped to tune it; on the six others the ICC
of double support is 0.86.

*Back view:* double support is **not** an independent result. The method as first
fixed overestimated it (+4.3 ± 3.7 points, ICC 0.20). The toe-off delay was then
corrected on two other people, and implausible double supports are now left out,
a rule prompted by one of these walks. It needs confirmation on new recordings.

A thirteenth person was analysed but has no reference events.

**Real videos, BioCV, MediaPipe** (23 front and 29 back walks scored): step width
+0.9 ± 0.9 cm (front) and +1.0 ± 1.1 cm (back). In front view 77 % of heel
strikes were found and 7 of 30 walks failed. Double support is overestimated by
49 ms from the back, and pelvic obliquity is unusable.

**Markers projected into a camera, with 2 px of noise.** This tests the method
without the pose model:

* BioCV, 7 people not used for tuning, 68 walks per view: step width 0.0 ± 0.3 cm
  (front) and −0.4 ± 0.4 cm (back), double support −11 ± 9 ms (r = 0.93) and
  −28 ± 10 ms (r = 0.89). From the back the delay is set for the toe point of
  Sapiens2, which leaves the ground later than the marker.
* Myokinesis, 10 healthy people and 5 patients with a neuromuscular disease,
  64 walks, virtual camera: step width r = 0.99 or more, double support r = 0.95
  to 0.98 in both groups. Heel strikes and toe offs come from another marker
  method there, so a constant offset is expected.

## Limits

* Sapiens2 was checked against motion capture on healthy adults only, one walk
  each. No real coronal video of a patient has been compared with a reference.
* From the back, check the toe offs by hand before using double support.
* Trunk lean is small in healthy walking (2 to 3°): the error is of the same
  order as the differences between these people.
* Heel strike relies on the foot being pitched up before contact. With foot
  drop, spasticity or a shuffling gait, check the events by eye or annotate
  them.
* Pelvic obliquity is exploratory: large ranges are underestimated (9° measured
  for 16° in one person). The hips are only a few tens of pixels apart.
* A usual walkway gives 4 to 8 steps per pass. Pool several passes before
  interpreting variability or asymmetry.

## Recording advice

* Fixed camera on a tripod, level, on the axis of the walkway, at about hip
  height. Do not zoom or follow the subject.
* Whole body in the frame, feet included, for at least 6 steps.
* Film walking towards the camera (double support is more
  accurate), 1080p or more, 60 frames per second.
* Measure stature: without it lengths are given in percent of height.
