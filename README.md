# Library Study-Seat Occupancy Monitor

Which labelled study seats are occupied, for how long, and whether the
floor is full — from one fixed camera. Built by Abdul Hanan.

## What it does

- **Detection:** YOLOv8n via OpenCV DNN (`yolov8n.onnx` shipped in this
  package, no torch/ultralytics at run time), every 3rd frame. Classes:
  person, plus belongings proxies (backpack, handbag, book, laptop).
- **Seat zones:** four configurable polygons in the 1280×720 working
  frame (defaults tuned to the demo footage: four seat places along one
  library table, A left to D right). A seat is OCCUPIED while a tracked
  person's centre-bottom point lies in it.
- **Analytics:** centroid tracking; per seat — occupied/free now,
  occupied time, utilisation %, sessions, current and longest session.
- **LONG SESSION** flag when one seat stays occupied continuously for
  `--long-seconds` (default 15 s, demo scale — use hours, e.g. 7200,
  for a real library). **FLOOR FULL** when every seat is occupied
  sustained for `--full-seconds` (default 3 s).
- **SEAT HELD proxy:** belongings on the table band (centre y ≥ 520, so
  shelf books do not count) in a FREE seat zone for `--held-seconds`
  (default 5 s) flag the seat as possibly held by belongings alone.
- Live occupancy board, timestamped event log, end-of-run summary.

## Honest limits

- Visible people in flat image zones only — not identity, attention or
  study recognition. A person standing at a seat counts it occupied.
- Counts are track segments, not distinct people; occlusion can split
  one reader into two tracks. A reader hidden behind shelves does not
  occupy a seat.
- SEAT HELD is a proxy only: a stack of shared books or a notebook on
  the table triggers it (exactly what happens in the demo). It never
  proves anyone is coming back.
- Redraw `SEATS` for your own reading room; a wide fixed view of
  separate tables is what this is designed for.

## Demo (real footage, honest note)

Real-mode run on fresh free-licence Mixkit footage "Girl doing homework
in a library" (Mixkit 4531, 23.2 s looped to 30 s): 900 frames, 300
detection rounds, 300 person detections (the reader found in every
round), 2 track segments (one per loop), peak 1 person. Seat C occupied
100% of the run (longest session 23.1 s, cut by the loop wrap), 1 LONG
SESSION flag; seats A/B/D free the whole clip. SEAT HELD fired 4 times
(2 per loop, seats A and B) on the stack of books and notebook left on
the table — the proxy working as designed, and also its limitation,
stated plainly. **FLOOR FULL did not fire** — only one of four seats is
taken in this clip; it is verified in simulation only (below).

Simulation (`--simulate`, rendered reading room, same pipeline, judged
from rendered pixels only — internal logic check, never the demo):
900 frames, 4 figures, 3 LONG SESSION flags, 1 SEAT HELD, 1 FLOOR FULL.

## Run it (Windows CMD)

```
pip install -r requirements.txt
python library_study_seat_occupancy_monitor.py --source pick
python library_study_seat_occupancy_monitor.py
python library_study_seat_occupancy_monitor.py --source 0
python library_study_seat_occupancy_monitor.py --source library.mp4 --loop --out demo.mp4
python library_study_seat_occupancy_monitor.py --source library.mp4 --long-seconds 7200
python library_study_seat_occupancy_monitor.py --simulate --duration 31 --out sim.mp4
```

No arguments (or `--source pick`) opens a file picker. Press Q to quit.
Outputs: the video plus `<name>_events.log` and `<name>_summary.txt`.
