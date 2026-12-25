#!/usr/bin/env python3
"""Local senses server — real local models, no Muse vision.

YOLOv8n runs in-process (.venv); PaddleOCR runs as a persistent worker
subprocess (ocr-venv) over a JSON-lines pipe, model loaded once.
Frames are analyzed in memory and never stored by default.

Usage:
  .venv/bin/python server/app.py                 # http://127.0.0.1:8765
  .venv/bin/python server/app.py --lan --https   # phone on same Wi-Fi + token
"""
import argparse, base64, hashlib, io, json, os, re, secrets, ssl, subprocess
import sys, threading, time, urllib.parse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(BASE, ".ultralytics"))

from PIL import Image  # noqa: E402
from ultralytics import YOLO  # noqa: E402

AR_LABELS = {
    "person": "شخص", "bicycle": "دراجة", "car": "سيارة", "motorcycle": "دراجة نارية",
    "bus": "حافلة", "truck": "شاحنة", "bottle": "قارورة", "cup": "كوب",
    "bowl": "وعاء", "chair": "كرسي", "couch": "أريكة", "bed": "سرير",
    "dining table": "طاولة", "tv": "تلفاز", "laptop": "لابتوب", "mouse": "فأرة",
    "keyboard": "لوحة مفاتيح", "cell phone": "هاتف", "book": "كتاب",
    "clock": "ساعة", "backpack": "حقيبة ظهر", "handbag": "حقيبة يد",
    "suitcase": "حقيبة سفر", "umbrella": "مظلة", "banana": "موز",
    "apple": "تفاح", "orange": "برتقال", "pizza": "بيتزا", "cake": "كيك",
    "dog": "كلب", "cat": "قط", "stop sign": "إشارة توقف", "bench": "مقعد",
    "refrigerator": "ثلاجة", "oven": "فرن", "microwave": "ميكروويف",
    "toothbrush": "فرشاة أسنان", "scissors": "مقص", "teddy bear": "دمية",
    "sports ball": "كرة", "wine glass": "كأس", "fork": "شوكة", "knife": "سكين",
    "spoon": "ملعقة", "sandwich": "ساندويتش", "broccoli": "بروكلي",
    "carrot": "جزر", "hot dog": "هوت دوغ", "donut": "دونات",
}
PRICE_RE = re.compile(
    r"(?:([$€£])\s?(\d{1,6}(?:[.,]\d{1,2})?)|(\d{1,7}(?:[.,]\d{1,2})?)\s?(DA|DZD|دج|دينار|\$|€|USD|EUR))",
    re.IGNORECASE)


class OcrWorker:
    def __init__(self):
        self.lock = threading.Lock()
        self.seq = 0
        self.proc = None
        self.start()

    def start(self):
        self.proc = subprocess.Popen(
            [os.path.join(BASE, "ocr-venv/bin/python"),
             os.path.join(HERE, "ocr_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            encoding="utf-8", bufsize=1)

    def ocr(self, image_b64):
        with self.lock:
            for attempt in (1, 2):
                try:
                    self.seq += 1
                    self.proc.stdin.write(json.dumps(
                        {"id": self.seq, "image_b64": image_b64}) + "\n")
                    self.proc.stdin.flush()
                    line = self.proc.stdout.readline()
                    if not line:
                        raise IOError("ocr worker closed")
                    return json.loads(line)
                except Exception:
                    if attempt == 2:
                        raise
                    self.start()  # restart once


class Senses:
    def __init__(self):
        t = time.time()
        self.yolo = YOLO(os.path.join(BASE, "models/yolov8n.pt"))
        self.yolo_lock = threading.Lock()
        print(f"YOLO loaded in {time.time()-t:.1f}s", flush=True)
        self.ocr = OcrWorker()
        self.cache = OrderedDict()  # sha256 -> (ts, result)
        self.cache_lock = threading.Lock()

    def analyze(self, raw: bytes, market: str):
        key = hashlib.sha256(raw).hexdigest()
        with self.cache_lock:
            hit = self.cache.get(key)
            if hit and time.time() - hit[0] < 60:
                self.cache.move_to_end(key)
                r = dict(hit[1]); r["cached"] = True
                return r
        t_all = time.time()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if max(img.size) > 960:
            img.thumbnail((960, 960))
        # OCR on a 640px-wide copy: ~2-3x faster, boxes scaled back below.
        ocr_img = img.copy()
        if ocr_img.width > 640:
            ocr_img.thumbnail((640, 640))
        ocr_scale = img.width / ocr_img.width
        buf = io.BytesIO(); ocr_img.save(buf, "JPEG", quality=85)
        frame_b64 = base64.b64encode(buf.getvalue()).decode()

        t = time.time()
        with self.yolo_lock:
            res = self.yolo(img, imgsz=640, conf=0.25, verbose=False)[0]
        yolo_ms = round((time.time() - t) * 1000)
        dets = []
        for b in res.boxes:
            label = res.names[int(b.cls)]
            dets.append({"label": label, "label_ar": AR_LABELS.get(label, label),
                         "conf": round(float(b.conf), 3),
                         "box": [round(float(x), 1) for x in b.xyxy[0].tolist()]})

        t = time.time()
        ocr_resp = self.ocr.ocr(frame_b64)
        ocr_ms = ocr_resp.get("ms", round((time.time() - t) * 1000))
        texts = ocr_resp.get("texts", []) if ocr_resp.get("ok") else []
        for tx in texts:
            if tx.get("box"):
                tx["box"] = [round(v * ocr_scale, 1) for v in tx["box"]]

        products = []
        for d in dets:
            x1, y1, x2, y2 = d["box"]
            near = []
            for tx in texts:
                if not tx.get("box"):
                    continue
                cx = (tx["box"][0] + tx["box"][2]) / 2
                cy = (tx["box"][1] + tx["box"][3]) / 2
                # inside the box, or just below it (shelf tag)
                if x1 - 10 <= cx <= x2 + 10 and y1 - 10 <= cy <= y2 + 60:
                    near.append(tx)
            ocr_text = " ".join(t["text"] for t in near).strip()
            price_tag = None
            for t in near:
                m = PRICE_RE.search(t["text"])
                if m:
                    price_tag = m.group(0).strip()
                    break
            query = ocr_text or d["label"]
            products.append({**d, "ocr_text": ocr_text, "price_tag": price_tag,
                             "price_verified": bool(price_tag),
                             "search_links": search_links(query, market)})
        # OCR-only products: a readable price tag YOLO missed still gets a
        # label (name = nearest non-price text above it), so shelves show
        # every priced item, not only COCO-class detections.
        covered = [p["box"] for p in products]
        for tx in texts:
            if not tx.get("box") or not PRICE_RE.search(tx["text"]):
                continue
            cx = (tx["box"][0] + tx["box"][2]) / 2
            cy = (tx["box"][1] + tx["box"][3]) / 2
            if any(x1 - 10 <= cx <= x2 + 10 and y1 - 10 <= cy <= y2 + 60
                   for x1, y1, x2, y2 in covered):
                continue
            name = ""
            best = 1e9
            for other in texts:
                if other is tx or not other.get("box") or PRICE_RE.search(other["text"]):
                    continue
                ocx = (other["box"][0] + other["box"][2]) / 2
                ocy = (other["box"][1] + other["box"][3]) / 2
                dist = abs(ocx - cx) + max(0, cy - ocy)
                if ocy <= cy and dist < best:
                    best, name = dist, other["text"]
            box = [max(0, tx["box"][0] - 30), max(0, tx["box"][1] - 90),
                   tx["box"][2] + 30, tx["box"][3] + 10]
            products.append({"label": "product", "label_ar": "منتج", "conf": tx["score"],
                             "box": box, "ocr_text": name,
                             "price_tag": PRICE_RE.search(tx["text"]).group(0).strip(),
                             "price_verified": True,
                             "search_links": search_links(name or tx["text"], market)})
            covered.append(box)
        result = {"ok": True, "width": img.width, "height": img.height,
                  "products": products, "texts": texts,
                  "yolo_ms": yolo_ms, "ocr_ms": ocr_ms,
                  "total_ms": round((time.time() - t_all) * 1000),
                  "cached": False,
                  "note": "الأسعار من ملصق الرف فقط؛ روابط البحث غير مؤكدة"}
        with self.cache_lock:
            self.cache[key] = (time.time(), result)
            while len(self.cache) > 128:
                self.cache.popitem(last=False)
        return result


def search_links(query, market):
    q = urllib.parse.quote_plus(query + " price")
    links = [{"name": "Google", "url": f"https://www.google.com/search?q={q}"}]
    if market == "dz":
        links.append({"name": "Google DZ",
                      "url": f"https://www.google.dz/search?q={urllib.parse.quote_plus(query + ' prix Algérie')}"})
    elif market == "eu":
        links.append({"name": "Amazon DE",
                      "url": f"https://www.amazon.de/s?k={urllib.parse.quote_plus(query)}"})
    else:
        links += [{"name": "Amazon",
                   "url": f"https://www.amazon.com/s?k={urllib.parse.quote_plus(query)}"},
                  {"name": "eBay",
                   "url": f"https://www.ebay.com/sch/i.html?_nkw={urllib.parse.quote_plus(query)}"},
                  {"name": "Walmart",
                   "url": f"https://www.walmart.com/search?q={urllib.parse.quote_plus(query)}"}]
    return links


SENSES = None
TOKEN = None
UI = open(os.path.join(HERE, "ui.html"), encoding="utf-8").read()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _authed(self, parsed):
        if not TOKEN:
            return True
        qs = urllib.parse.parse_qs(parsed.query)
        return (self.headers.get("X-Token") == TOKEN
                or qs.get("token", [None])[0] == TOKEN)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            if not self._authed(parsed):
                return self._send(401, "token required", "text/plain")
            return self._send(200, UI, "text/html; charset=utf-8")
        if parsed.path == "/api/health":
            return self._send(200, json.dumps(
                {"ok": True, "models": ["yolov8n", "paddleocr-mobile-ar"]}))
        return self._send(404, json.dumps({"ok": False, "error": "not found"}))

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/frame":
            return self._send(404, json.dumps({"ok": False, "error": "not found"}))
        if not self._authed(parsed):
            return self._send(401, json.dumps({"ok": False, "error": "bad token"}))
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 8 * 1024 * 1024:
                return self._send(413, json.dumps({"ok": False, "error": "frame too large"}))
            payload = json.loads(self.rfile.read(length))
            b64 = payload["image"].split(",", 1)[-1]
            raw = base64.b64decode(b64)
            result = SENSES.analyze(raw, payload.get("market", "us"))
            return self._send(200, json.dumps(result, ensure_ascii=False))
        except Exception as e:
            return self._send(500, json.dumps(
                {"ok": False, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False))


def ensure_cert(lan_ip):
    cert_dir = os.path.join(HERE, "certs")
    os.makedirs(cert_dir, exist_ok=True)
    cert, key = os.path.join(cert_dir, "cert.pem"), os.path.join(cert_dir, "key.pem")
    if not (os.path.exists(cert) and os.path.exists(key)):
        san = f"DNS:localhost,IP:127.0.0.1" + (f",IP:{lan_ip}" if lan_ip else "")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048",
                        "-keyout", key, "-out", cert, "-days", "365", "-nodes",
                        "-subj", "/CN=senses-local", "-addext", f"subjectAltName={san}"],
                       check=True, capture_output=True)
    return cert, key


def lan_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return None
    finally:
        s.close()


def main():
    global SENSES, TOKEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lan", action="store_true",
                    help="bind 0.0.0.0 and require a random token")
    ap.add_argument("--https", action="store_true",
                    help="self-signed HTTPS (needed for phone camera on LAN)")
    ap.add_argument("--token", default=None)
    args = ap.parse_args()

    host = "0.0.0.0" if args.lan else "127.0.0.1"
    TOKEN = args.token or (secrets.token_urlsafe(9) if args.lan else None)
    SENSES = Senses()
    # Warm OCR worker so first frame is not the model-load frame.
    warm = Image.new("RGB", (320, 120), "white")
    buf = io.BytesIO(); warm.save(buf, "JPEG")
    SENSES.analyze(buf.getvalue(), "us")

    server = ThreadingHTTPServer((host, args.port), Handler)
    scheme = "http"
    ip = lan_ip() if args.lan else None
    if args.https:
        cert, key = ensure_cert(ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    print(f"senses server: {scheme}://127.0.0.1:{args.port}/", flush=True)
    if args.lan:
        print(f"phone (same Wi-Fi): {scheme}://{ip}:{args.port}/?token={TOKEN}",
              flush=True)
        if not args.https:
            print("WARNING: phone browsers block camera on plain-http LAN; "
                  "use --https", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
