#!/usr/bin/env python3
"""
Library study-seat occupancy monitor -- which labelled
study seats are occupied, for how long, and whether the
floor is full, from one fixed camera.

What it does:
    * Detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at
      run time), every 3rd frame. Classes used: person,
      plus belongings proxies (backpack, handbag, book,
      laptop). Confidence threshold --conf (default 0.25).
    * Seat zones -- four configurable polygons in the
      1280x720 working frame (defaults tuned to the demo
      footage: four seat places along one library table,
      A left to D right). A seat is OCCUPIED while a
      tracked person's centre-bottom point lies in it.
    * Occupancy analytics -- centroid tracking; per seat:
      occupied/free now, occupied time, utilisation %,
      sessions, current session length, longest session.
    * LONG SESSION flag when one seat stays occupied
      continuously for --long-seconds (default 15 s, a
      demo-scale value -- use e.g. 7200 for a real
      library). FLOOR FULL when every seat is occupied
      sustained for --full-seconds (default 3 s).
    * SEAT HELD proxy -- belongings (backpack/handbag/
      book/laptop) seen in a FREE seat zone for
      --held-seconds (default 5 s) flag the seat as
      possibly held by belongings alone. This is a
      proxy only, and only belongings on the table
      band (centre y >= 520) count, so shelf books do
      not hold seats: books left on a shared table, or a
      laptop beside its owner in the next seat, can
      trigger it. It never proves anyone is coming back.
    * Live occupancy board in the bottom strip, a
      timestamped event log and an end-of-run summary
      next to the output video.

Honest limits -- read before trusting a number:
    * This measures VISIBLE people in flat image zones.
      It is not identity, attention or study recognition:
      a person standing at a seat counts it occupied.
    * Counts are track segments, not distinct people:
      a missed detection or occlusion can split one
      person into two tracks. A person hidden behind
      shelves or another reader does not occupy a seat.
    * Seat membership uses one point of the person box
      and flat image polygons, not a floor plan. Redraw
      SEATS for your own reading room -- a wide fixed
      view of separate tables is what this is designed
      for. In the demo clip only one of the four seat
      places is taken, so FLOOR FULL does not fire on
      real footage; it is verified in simulation only.
    * Occupied times accumulate between detection rounds
      (0.1 s steps); a session still running when the
      video ends or loops is cut there, not completed.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered reading room: three
                figures hold seats past the long-session
                threshold, belongings alone hold the
                fourth seat, then a fourth figure arrives
                so FLOOR FULL fires -- fed through the SAME
                tracking/occupancy logic via a colour-blob
                detection source on the rendered pixels;
                it never reads ground truth. Internal
                logic check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python library_study_seat_occupancy_monitor.py --source pick
    python library_study_seat_occupancy_monitor.py
    python library_study_seat_occupancy_monitor.py --source 0
    python library_study_seat_occupancy_monitor.py --source library.mp4 --loop --out demo.mp4
    python library_study_seat_occupancy_monitor.py --source library.mp4 --long-seconds 7200
    python library_study_seat_occupancy_monitor.py --simulate --duration 31 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "yolov8n.onnx")
CLASSES = {0: "person", 24: "backpack", 26: "handbag",
           63: "laptop", 73: "book"}
BELONGINGS = {"backpack", "handbag", "laptop", "book"}
# default seat zones (1280x720), tuned to the demo footage:
# four seat places along one library table; the reader sits
# at seat C. Zones extend past the frame bottom so box
# jitter does not flicker membership. Redraw for your room.
SEATS = [
    ("A SEAT 1", [(0, 300), (320, 300), (320, 760),
                  (0, 760)], (0, 200, 120)),
    ("B SEAT 2", [(320, 300), (560, 300), (560, 760),
                  (320, 760)], (0, 165, 255)),
    ("C SEAT 3", [(560, 300), (920, 300), (920, 760),
                  (560, 760)], (255, 140, 0)),
    ("D SEAT 4", [(920, 300), (1280, 300), (1280, 760),
                  (920, 760)], (200, 80, 200)),
]
TRACK_COLOURS = [(255, 0, 255), (0, 255, 255), (0, 255, 0),
                 (255, 128, 0), (128, 0, 255), (0, 128, 255),
                 (255, 255, 0), (255, 0, 128)]


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


class YoloSeats:
    """YOLOv8n person + belongings detection through
    OpenCV DNN. Returns [(box, conf, label), ...] with
    cross-class duplicates removed (highest conf wins)."""

    def __init__(self, model=MODEL, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]          # 84 x 8400
        dets = []
        for cls, label in CLASSES.items():
            scores = out[4 + cls]
            idx = np.where(scores > self.conf)[0]
            boxes, confs = [], []
            for j in idx:
                cx = out[0, j] / 640 * WORK_W
                cy = out[1, j] / 640 * WORK_H
                w = out[2, j] / 640 * WORK_W
                h = out[3, j] / 640 * WORK_H
                boxes.append([cx - w / 2, cy - h / 2, w, h])
                confs.append(float(scores[j]))
            if boxes:
                keep = cv2.dnn.NMSBoxes(boxes, confs,
                                        self.conf, 0.45)
                for k in np.array(keep).flatten():
                    dets.append((tuple(boxes[k]), confs[k], label))
        dets.sort(key=lambda d: -d[1])
        kept = []
        for d in dets:
            if all(_iou(d[0], k[0]) < 0.5 for k in kept):
                kept.append(d)
        return kept


# simulation colour-blob source: magenta figures (person)
# and cyan blocks (belongings), judged from rendered
# pixels only, never from ground truth
def blob_detections(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    dets = []
    for lo, hi, label in (((140, 120, 80), (160, 255, 255),
                           "person"),
                          ((85, 120, 80), (95, 255, 255),
                           "backpack")):
        mask = cv2.inRange(hsv, lo, hi)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) > 400:
                x, y, w, h = cv2.boundingRect(c)
                dets.append(((float(x), float(y), float(w),
                              float(h)), 1.0, label))
    return dets


class Track:
    _next = 1

    def __init__(self, box, t):
        self.id = Track._next
        Track._next += 1
        self.box = box
        self.centre = self._centre(box)
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.seat = None

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    @property
    def foot(self):
        x, y, w, h = self.box
        return (x + w / 2, y + h)

    def update(self, box, t, dt):
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.centre, self.last, self.missed = box, c, t, 0


class SeatState:
    def __init__(self, name, poly, colour):
        self.name = name
        self.poly = np.array(poly, np.int32)
        self.colour = colour
        self.now = 0
        self.occupied_time = 0.0
        self.free_time = 0.0
        self.streak = 0.0
        self.longest_streak = 0.0
        self.long_fired = False
        self.long_flags = 0
        self.sessions = 0
        self.held_streak = 0.0
        self.held_fired = False
        self.held_flags = 0
        self.belongings_now = 0

    @property
    def utilisation(self):
        total = self.occupied_time + self.free_time
        return 100.0 * self.occupied_time / total if total else 0.0


class SeatMonitor:
    """Per-seat occupied/free analytics; flags long
    sessions, belongings-held seats and a full floor."""

    def __init__(self, long_seconds=15.0, full_seconds=3.0,
                 held_seconds=5.0):
        self.seats = [SeatState(n, p, c) for n, p, c in SEATS]
        self.long_seconds = long_seconds
        self.full_seconds = full_seconds
        self.held_seconds = held_seconds
        self.tracks = []
        self.events = []
        self.rounds = 0
        self.detections = 0
        self.belonging_detections = 0
        self.tracks_total = 0
        self.peak_people = 0
        self.people_now = 0
        self.full_episodes = 0
        self.full_now = False
        self._full_since = None
        self._last_t = None

    @property
    def long_flags(self):
        return sum(s.long_flags for s in self.seats)

    @property
    def held_flags(self):
        return sum(s.held_flags for s in self.seats)

    @property
    def long_now(self):
        return any(s.streak >= self.long_seconds
                   for s in self.seats)

    def _seat_of_point(self, pt):
        for i, s in enumerate(self.seats):
            if cv2.pointPolygonTest(
                    s.poly, (float(pt[0]), float(pt[1])),
                    False) >= 0:
                return i
        return None

    def reset_inflight(self, t):
        """Video loop wrap: tracks and running streaks are
        discarded (occupied/free totals are kept)."""
        self.events.append(
            (t, "tracks and session streaks reset at loop "
                "wrap (occupied/free totals kept)"))
        self.tracks = []
        for s in self.seats:
            s.now = 0
            s.streak = 0.0
            s.long_fired = False
            s.held_streak = 0.0
            s.held_fired = False
        self.full_now = False
        self._full_since = None

    def update(self, dets, t):
        self.rounds += 1
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        people = [d for d in dets if d[2] == "person"]
        # belongings only count on the table band (centre
        # y >= 520): books on the shelves behind would
        # otherwise "hold" every free seat
        things = [d for d in dets if d[2] in BELONGINGS
                  and Track._centre(d[0])[1] >= 520]
        self.detections += len(people)
        self.belonging_detections += len(things)
        # greedy matching on velocity-predicted centres
        pairs = []
        for tr in self.tracks:
            gap = min(t - tr.last, 1.0)
            px = tr.centre[0] + tr.vel[0] * gap
            py = tr.centre[1] + tr.vel[1] * gap
            for det in people:
                c = Track._centre(det[0])
                d = math.hypot(c[0] - px, c[1] - py)
                if d < 220.0:
                    pairs.append((d, tr, det))
        pairs.sort(key=lambda p: p[0])
        matched_tracks, matched_dets = set(), set()
        for d, tr, det in pairs:
            if id(tr) in matched_tracks or id(det) in matched_dets:
                continue
            matched_tracks.add(id(tr))
            matched_dets.add(id(det))
            tr.update(det[0], t, dt)
        for tr in self.tracks:
            if id(tr) not in matched_tracks:
                tr.missed += 1
        for det in people:
            if id(det) not in matched_dets:
                tr = Track(det[0], t)
                self.tracks.append(tr)
                self.tracks_total += 1
        self.tracks = [tr for tr in self.tracks
                       if tr.missed <= 15]

        for s in self.seats:
            s.now = 0
            s.belongings_now = 0
        self.people_now = 0
        for tr in self.tracks:
            if tr.missed:
                continue
            self.people_now += 1
            si = self._seat_of_point(tr.foot)
            if si != tr.seat:
                if si is not None:
                    self.events.append(
                        (t, f"track {tr.id} sat at "
                            f"{self.seats[si].name}"))
                tr.seat = si
            if si is not None:
                self.seats[si].now += 1
        for box, _conf, _label in things:
            si = self._seat_of_point(Track._centre(box))
            if si is not None:
                self.seats[si].belongings_now += 1
        self.peak_people = max(self.peak_people, self.people_now)

        for s in self.seats:
            if s.now:
                if s.streak == 0.0 and dt > 0:
                    s.sessions += 1
                s.occupied_time += dt
                s.streak += dt
                s.longest_streak = max(s.longest_streak, s.streak)
                if (s.streak >= self.long_seconds
                        and not s.long_fired):
                    s.long_fired = True
                    s.long_flags += 1
                    self.events.append(
                        (t, f"LONG SESSION: {s.name} occupied "
                            f"continuously for {s.streak:.1f} s "
                            f"(threshold "
                            f"{self.long_seconds:.0f} s)"))
                s.held_streak = 0.0
                s.held_fired = False
            else:
                s.free_time += dt
                s.streak = 0.0
                s.long_fired = False
                if s.belongings_now:
                    s.held_streak += dt
                    if (s.held_streak >= self.held_seconds
                            and not s.held_fired):
                        s.held_fired = True
                        s.held_flags += 1
                        self.events.append(
                            (t, f"SEAT HELD (proxy): belongings "
                                f"in free {s.name} for "
                                f"{s.held_streak:.1f} s"))
                else:
                    s.held_streak = 0.0
                    s.held_fired = False

        if all(s.now for s in self.seats):
            if self._full_since is None:
                self._full_since = t
            if (not self.full_now
                    and t - self._full_since >= self.full_seconds):
                self.full_now = True
                self.full_episodes += 1
                self.events.append(
                    (t, f"FLOOR FULL: every seat occupied for "
                        f"{t - self._full_since:.1f} s"))
        else:
            self._full_since = None
            self.full_now = False


def _figure(img, x, foot_y):
    cv2.circle(img, (int(x), int(foot_y - 128)), 17,
               (255, 0, 255), -1)
    cv2.rectangle(img, (int(x - 19), int(foot_y - 112)),
                  (int(x + 19), int(foot_y)), (255, 0, 255), -1)


def render_sim(t):
    """Rendered reading room; judged from pixels only.
    Seats A/B/C held from 0 s (LONG SESSION at 15 s),
    belongings alone at D (SEAT HELD at 5 s), a fourth
    figure takes D at 20 s so FLOOR FULL fires ~23 s."""
    img = np.full((WORK_H, WORK_W, 3), (210, 205, 195), np.uint8)
    for x in range(60, WORK_W, 220):       # book shelves
        cv2.rectangle(img, (x, 60), (x + 180, 300),
                      (120, 95, 70), -1)
        for y in (110, 170, 230):
            cv2.line(img, (x, y), (x + 180, y), (80, 60, 40), 4)
    cv2.rectangle(img, (0, 560), (WORK_W, WORK_H),
                  (175, 170, 160), -1)          # floor
    cv2.rectangle(img, (40, 600), (1240, 640),
                  (90, 70, 50), -1)             # table
    _figure(img, 160, 600)                      # seat A
    _figure(img, 440, 600)                      # seat B
    _figure(img, 740, 600)                      # seat C
    if t < 20.0:
        # cyan belongings block alone at seat D
        cv2.rectangle(img, (1060, 540), (1140, 600),
                      (255, 255, 0), -1)
    else:
        _figure(img, 1100, 600)                 # seat D taken
    cv2.putText(img, "SIMULATION - internal logic check only",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (40, 40, 40), 2)
    return img


def draw_canvas(frame, mon, t, title):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    for s in mon.seats:
        pts = np.array([(int(x * sx), int(y * sy))
                        for x, y in s.poly], np.int32)
        overlay = small.copy()
        cv2.fillPoly(overlay, [pts], s.colour)
        small = cv2.addWeighted(overlay, 0.12, small, 0.88, 0)
        cv2.polylines(small, [pts], True, s.colour, 2)
        state = "OCCUPIED" if s.now else "FREE"
        if not s.now and s.held_streak >= mon.held_seconds:
            state = "HELD?"
        label = f"{s.name} {state}"
        ly = max(22, int(pts[0][1]) + 22)
        cv2.putText(small, label, (int(pts[0][0]) + 6, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, s.colour, 2)
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        x, y, w, h = tr.box
        col = TRACK_COLOURS[(tr.id - 1) % len(TRACK_COLOURS)]
        q1 = (int(x * sx), int(y * sy))
        q2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, q1, q2, col, 2)
        seat = ("-" if tr.seat is None
                else mon.seats[tr.seat].name.split()[0])
        label = f"#{tr.id} SEAT {seat}"
        ly = max(24, q1[1])
        cv2.rectangle(small, (q1[0], ly - 24),
                      (q1[0] + 14 + len(label) * 11, ly),
                      (20, 20, 20), -1)
        cv2.putText(small, label, (q1[0] + 6, ly - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small

    by = VIDEO_H
    occupied = sum(1 for s in mon.seats if s.now)
    if mon.full_now:
        status, head_col = "FLOOR FULL", (40, 40, 180)
    elif mon.long_now:
        status, head_col = "LONG SESSION", (30, 120, 190)
    else:
        status = f"{occupied} OF {len(mon.seats)} SEATS OCCUPIED"
        head_col = (70, 110, 60)
    cv2.rectangle(canvas, (0, by), (CANVAS_W, by + 52),
                  head_col, -1)
    cv2.putText(canvas, status, (18, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (CANVAS_W - 150, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    for i, s in enumerate(mon.seats):
        cv2.putText(
            canvas,
            f"{s.name}: {'OCCUPIED' if s.now else 'FREE'} "
            f"{s.utilisation:5.1f}%  OCC {s.occupied_time:5.1f}s "
            f"FREE {s.free_time:5.1f}s  SESSION {s.streak:5.1f}s "
            f"SESSIONS {s.sessions}",
            (18, by + 84 + i * 26), cv2.FONT_HERSHEY_SIMPLEX,
            0.58, s.colour if s.now else (170, 170, 170), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"),
                   ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[1])
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--long-seconds", type=float, default=15.0,
                    help="continuous occupied seconds before "
                         "LONG SESSION (demo scale; use "
                         "hours for a real library)")
    ap.add_argument("--full-seconds", type=float, default=3.0)
    ap.add_argument("--held-seconds", type=float, default=5.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    mon = SeatMonitor(long_seconds=args.long_seconds,
                      full_seconds=args.full_seconds,
                      held_seconds=args.held_seconds)
    cap = None
    detector = None
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit()
                               else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloSeats(conf=args.conf)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (CANVAS_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append(
                        (t, f"video loop {loops} (source "
                            f"restarted; tracks reset)"))
                    mon.reset_inflight(t)
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            dets = blob_detections(frame) if args.simulate \
                else detector.detect(frame)
            mon.update(dets, t)
        canvas = draw_canvas(frame, mon, t, "")
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Library Study-Seat Occupancy Monitor",
                       canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"video loops: {loops}",
             f"person detections: {mon.detections}",
             f"belongings detections: "
             f"{mon.belonging_detections}",
             f"track segments: {mon.tracks_total}",
             f"peak people: {mon.peak_people}",
             f"people at end: {mon.people_now}",
             f"long-session threshold (s): "
             f"{mon.long_seconds:.1f}",
             f"long-session flags: {mon.long_flags}",
             f"seat-held proxy flags: {mon.held_flags}",
             f"floor-full episodes: {mon.full_episodes}"]
    for s in mon.seats:
        lines += [
            f"seat {s.name}: utilisation "
            f"{s.utilisation:.1f}%, occupied "
            f"{s.occupied_time:.1f} s, free {s.free_time:.1f} s, "
            f"sessions {s.sessions}, longest session "
            f"{s.longest_streak:.1f} s, session at end "
            f"{s.streak:.1f} s, long flags {s.long_flags}, "
            f"held flags {s.held_flags}"]
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
