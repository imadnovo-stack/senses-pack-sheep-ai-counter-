#!/usr/bin/env python3
"""Persistent PaddleOCR worker. Protocol: one JSON line in, one JSON line out.
Input:  {"id": n, "image_b64": "..."}
Output: {"id": n, "ok": true, "texts": [{"text","score","box":[x1,y1,x2,y2]}]}
Runs under ocr-venv; model loaded once. Frames decoded in memory, never stored.
"""
import base64, io, json, os, sys, time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(BASE, "models", "paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# Keep stdout clean for the protocol: paddle logs go to stderr.
_real_stdout = sys.stdout
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from paddleocr import PaddleOCR  # noqa: E402

t0 = time.time()
OCR = PaddleOCR(
    lang="ar",
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="arabic_PP-OCRv5_mobile_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,  # oneDNN crashes on this VM
)
print(f"ocr worker ready in {time.time()-t0:.1f}s", file=sys.stderr, flush=True)


def run(image_b64: str):
    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR for paddle
    texts = []
    for result in OCR.predict(arr):
        polys = result.get("rec_polys") or result.get("dt_polys") or []
        for i, (text, score) in enumerate(zip(result.get("rec_texts", []),
                                              result.get("rec_scores", []))):
            box = None
            if i < len(polys):
                p = np.asarray(polys[i], dtype=float)
                box = [round(float(p[:, 0].min()), 1), round(float(p[:, 1].min()), 1),
                       round(float(p[:, 0].max()), 1), round(float(p[:, 1].max()), 1)]
            texts.append({"text": text, "score": round(float(score), 3), "box": box})
    return texts


def main():
    out = _real_stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = {}
        try:
            req = json.loads(line)
            t = time.time()
            texts = run(req["image_b64"])
            resp = {"id": req.get("id"), "ok": True, "texts": texts,
                    "ms": round((time.time() - t) * 1000)}
        except Exception as e:  # keep worker alive
            resp = {"id": req.get("id"), "ok": False, "error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(resp, ensure_ascii=False) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
