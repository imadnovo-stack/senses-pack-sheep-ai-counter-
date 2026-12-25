"""Live sheep in/out counter for Imad Amara.

Camera (barn door) -> Dahua XVR -> RTSP sub-stream -> this script (YOLO + tracker)
-> line-crossing count -> counts.json + events.csv (+ optional webhook alert).

Live use (password stays out of the command line / shell history):
    export SHEEP_RTSP_URL='rtsp://USER:PASS@XVR_IP:554/cam/realmonitor?channel=3&subtype=1'
    python sheep_counter.py --initial-inside 42

Test on a recorded clip first if available:
    python sheep_counter.py --source clip.mp4 --initial-inside 0

Sheep = COCO class 18. Direction: a track whose centre moves from above the
line to below it counts as "in" by default; pass --flip if the camera is
mounted the other way round (check with one known crossing, then set it once).
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone


class LineCounter:
    """Counts line crossings per track, both ways, with hysteresis.

    A sheep that goes in and later comes back out on the same track id is
    counted twice (once each way) -- the v1 script counted it only once.
    The dead-band around the line stops jitter on the line double-counting.
    """

    def __init__(self, line_frac=0.5, flip=False, initial_inside=0, dead_band=0.02):
        self.line_frac = line_frac
        self.flip = flip
        self.dead_band = dead_band
        self.counts = {"in": 0, "out": 0}
        self.by_size = {k: {"in": 0, "out": 0} for k in ("large", "medium", "small")}
        self.size_seq = {k: 0 for k in self.by_size}
        self.initial_inside = initial_inside
        self.side = {}  # track_id -> -1 (above) / +1 (below), last firm side

    @property
    def inside(self):
        return self.initial_inside + self.counts["in"] - self.counts["out"]

    @staticmethod
    def size_class(height_frac):
        """Relative size from bbox height / frame height. Calibrate on site:
        thresholds assume a fixed overhead barn-door camera; size alone does
        NOT identify an individual sheep reliably."""
        return "large" if height_frac >= 0.45 else "medium" if height_frac >= 0.28 else "small"

    def update(self, track_id, centre_y_frac, height_frac=None):
        """Feed one detection. Returns 'in', 'out', or None."""
        if centre_y_frac < self.line_frac - self.dead_band:
            side = -1
        elif centre_y_frac > self.line_frac + self.dead_band:
            side = 1
        else:
            return None  # inside the dead-band: no firm side yet
        prev = self.side.get(track_id)
        self.side[track_id] = side
        if prev is None or prev == side:
            return None
        direction = "in" if (prev == -1 and side == 1) else "out"
        if self.flip:
            direction = "out" if direction == "in" else "in"
        self.counts[direction] += 1
        if height_frac is not None:
            cls = self.size_class(height_frac)
            self.by_size[cls][direction] += 1
            self.size_seq[cls] += 1
            self.last_size = (cls, f"{cls[0].upper()}{self.size_seq[cls]:02d}")
        else:
            self.last_size = (None, None)
        return direction

    def state(self):
        return {
            "in": self.counts["in"],
            "out": self.counts["out"],
            "inside_now": self.inside,
            "initial_inside": self.initial_inside,
            "by_size": self.by_size,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }


def write_state(path, counter):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(counter.state(), f, indent=2)
    os.replace(tmp, path)  # atomic: a dashboard never reads a half file


def log_event(path, direction, track_id, counter):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "direction", "track_id", "in_total", "out_total", "inside_now"])
        s = counter.state()
        cls, code = getattr(counter, "last_size", (None, None))
        w.writerow([s["updated_at"], direction, track_id, cls, code, s["in"], s["out"], s["inside_now"]])


def send_alert(direction, counter):
    """Optional webhook (e.g. a Telegram/WhatsApp bridge). URL from env only."""
    url = os.environ.get("SHEEP_ALERT_WEBHOOK")
    if not url:
        return
    payload = json.dumps({"direction": direction, **counter.state()}).encode()
    req = urllib.request.Request(url, data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
    except Exception as e:  # counting must never stop because an alert failed
        print(f"alert failed (counting continues): {e}", file=sys.stderr)


def run_once(model, source, counter, args):
    """One pass over the stream. Returns when the stream ends/drops."""
    for r in model.track(source=source, classes=[18], persist=True,
                         stream=True, verbose=False, imgsz=args.imgsz,
                         conf=args.conf):
        if r.boxes.id is None:
            continue
        h = r.orig_shape[0]
        for tid, box in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist()):
            cy_frac = ((box[1] + box[3]) / 2) / h
            direction = counter.update(tid, cy_frac, (box[3] - box[1]) / h)
            if direction:
                write_state(args.out, counter)
                log_event(args.events, direction, tid, counter)
                send_alert(direction, counter)
                print(counter.state(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.environ.get("SHEEP_RTSP_URL"),
                    help="video file or RTSP URL (default: $SHEEP_RTSP_URL)")
    ap.add_argument("--line", type=float, default=0.5,
                    help="counting line, fraction of frame height")
    ap.add_argument("--flip", action="store_true",
                    help="swap in/out (camera mounted the other way)")
    ap.add_argument("--initial-inside", type=int, default=0,
                    help="sheep already inside when the counter starts")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--out", default="counts.json")
    ap.add_argument("--events", default="events.csv")
    args = ap.parse_args()
    if not args.source:
        sys.exit("Set SHEEP_RTSP_URL or pass --source (clip.mp4 / rtsp://...)")
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Install first: pip install ultralytics opencv-python")

    counter = LineCounter(args.line, args.flip, args.initial_inside)
    write_state(args.out, counter)
    model = YOLO(args.model)
    live = args.source.startswith("rtsp://")
    while True:
        try:
            run_once(model, args.source, counter, args)
        except Exception as e:
            if not live:
                raise
            print(f"stream error, reconnecting in 10s: {e}", file=sys.stderr)
        if not live:
            break
        print("stream ended, reconnecting in 10s", file=sys.stderr)
        time.sleep(10)  # XVR reboot / network drop must not kill the counter
    write_state(args.out, counter)
    print(counter.state())


if __name__ == "__main__":
    main()
