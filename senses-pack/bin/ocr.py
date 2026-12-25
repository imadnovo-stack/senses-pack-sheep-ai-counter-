#!/usr/bin/env python3
"""OCR an image (Arabic + English) with PaddleOCR mobile models, CPU.

Usage: ocr-venv/bin/python bin/ocr.py <image> [lang]
lang defaults to ar (Arabic recognition model, also reads English).
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", os.path.join(BASE, "models", "paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    lang = sys.argv[2] if len(sys.argv) > 2 else "ar"
    kwargs = dict(
        lang=lang,
        text_detection_model_name="PP-OCRv5_mobile_det",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,  # oneDNN path crashes on this VM (pir ArrayAttribute)
    )
    if lang == "ar":
        kwargs["text_recognition_model_name"] = "arabic_PP-OCRv5_mobile_rec"
    ocr = PaddleOCR(**kwargs)
    for result in ocr.predict(sys.argv[1]):
        for text, score in zip(result.get("rec_texts", []), result.get("rec_scores", [])):
            print(f"{float(score):.3f}\t{text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
