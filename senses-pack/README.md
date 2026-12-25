# Local senses pack — Imad Amara

Installed 2026-12-23 on this VM in `~/workspace/senses/` with a durable Python venv at `.venv` (Python 3.12.3, CPU-only PyTorch). No sudo, no credentials, no user private files used in tests.

## Installed and tested

| Sense | Package / version | Model | Model size | License |
|---|---|---|---|---|
| Eyes — object detection | ultralytics 8.4.254, torch 2.16.0+cpu, torchvision 0.29.2+cpu, opencv-python 5.1.0.95 | `models/yolov8n.pt` (YOLOv8 nano) | 6.3 MB | AGPL-3.0 |
| Ears — transcription | openai-whisper 20250625 | `models/whisper/base.pt` (Whisper base) | 139 MB | MIT |
| Ears — voice activity | silero-vad 6.3 (ONNX) | bundled in package | — | MIT |
| Mouth — Arabic TTS | piper-tts 1.9.2, onnxruntime 1.32.0 | `models/ar_JO-kareem-medium.onnx` (ar_JO kareem medium) | 61 MB | Piper GPL-3.0 |

Note: Whisper was installed with `--no-deps` plus its CPU-needed dependencies (numba, tiktoken, tqdm, more-itertools) to avoid the 285.7 MB Triton GPU wheel, whose download also failed mid-transfer (186.6/285.7 MB, incomplete-download). CPU transcription works without Triton, as tested below.

## Commands

```sh
cd ~/workspace/senses

# Eyes: detect objects in an image
.venv/bin/python bin/detect.py samples/bus.jpg
.venv/bin/python bin/detect.py /path/to/image.jpg

# Mouth: Arabic text to speech (stdin -> wav)
printf 'مرحبا عماد' | bin/speak-ar.sh output/hello.wav

# Ears: transcribe (optional language code, e.g. ar / en / fr)
.venv/bin/python bin/transcribe.py output/piper-ar.wav ar

# Ears: speech timestamps (needs 16 kHz mono wav)
ffmpeg -y -i input.wav -ar 16000 -ac 1 samples/input-16k.wav
.venv/bin/python bin/vad.py samples/input-16k.wav
```

## Test evidence (2026-12-23)

- Piper Arabic: input «مرحبا عماد، هذه تجربة صوت عربي محلي.» → `output/piper-ar.wav`, 5.36 s, 22050 Hz mono, 232 KB. Fresh-shell re-verify: «تجربة أخيرة» → `output/piper-verify.wav`, 1.81 s, 79,916 bytes.
- Whisper base on that Arabic wav (language=ar): `مرحبا عمد هذه تجربة سوت عربية محل.` — close to the input; base model Arabic errors on عماد/صوت/محلي. Use a larger model later if accuracy matters.
- Silero VAD on the same audio at 16 kHz: `[{'start': 0.2, 'end': 1.6}, {'start': 2.0, 'end': 5.3638125}]` seconds.
- YOLOv8n on Ultralytics sample `samples/bus.jpg`: bus 0.873, person 0.866, person 0.853, person 0.825, person 0.261, stop sign 0.255 (boxes printed by the wrapper). Re-verified from a fresh shell with identical output.

## Second phase — tried 2026-12-23/24, both work on CPU

Separate venvs so the pack above stays untouched: `ocr-venv/` (PaddleOCR)
and `cosy-venv/` (CosyVoice; reuses the main venv's CPU PyTorch via a `.pth`).

| Sense | Package / version | Model | Model size | License |
|---|---|---|---|---|
| Eyes — OCR (Arabic+English) | paddleocr 3.8.0, paddlepaddle 3.3.1, paddlex 3.8.0 | `models/paddlex/` PP-OCRv5_mobile_det + arabic_PP-OCRv5_mobile_rec | 13 MB | Apache-2.0 |
| Mouth — CosyVoice TTS | repo clone in `CosyVoice/` (2026-12-11) + minimal CPU deps | `models/CosyVoice-300M-SFT` (smallest model) | 2.5 GB | Apache-2.0 |

```sh
cd ~/workspace/senses

# Eyes: OCR an image (Arabic model, also reads English)
ocr-venv/bin/python bin/ocr.py samples/ocr-test.png

# Mouth: CosyVoice English/Chinese SFT voice (no Arabic speaker in 300M-SFT)
cosy-venv/bin/python bin/cosyvoice-test.py "Hello Imad" 英文女 output/cosy.wav
```

Test evidence:

- PaddleOCR on generated `samples/ocr-test.png` («مرحبا عماد 123» /
  "Hello Imad 2026" / "PaddleOCR test"): output
  `0.947 مرحبا عماد`, `0.995 Hello Imad 2026`, `0.953 PaddleOcR test`
  (the 123 was dropped; OCR casing error). 5.9 s total, peak RAM 629 MB
  with the mobile models. Notes: the default server detection model peaked
  at 2.9 GB RAM and the oneDNN path crashes on this VM
  (`pir::ArrayAttribute` NotImplementedError), so the wrapper sets
  `enable_mkldnn=False` and pins the mobile det/rec models.
- CosyVoice-300M-SFT on CPU: model load 70.7 s, peak RAM 3,973 MB;
  "Hello Imad, this is CosyVoice on CPU." (英文女) → `output/cosyvoice-test.wav`,
  2.83 s at 22050 Hz, synthesis 36 s (RTF ≈ 12.7× slower than real time).
  Whisper base heard it as "Halloween mid, this is Kazy Voice on Chuu Ayya."
  — intelligible English, imperfect. Speakers: 中文女/中文男/日语男/粤语女/
  英文女/英文男/韩语女 — no Arabic; Piper stays the Arabic voice.
  Upstream `requirements.txt` targets CUDA (onnxruntime-gpu, tensorrt,
  deepspeed, Python 3.10); only the CPU-needed subset was installed.
  Bigger models for reference: CosyVoice2-0.5B 4.9 GB, Fun-CosyVoice3 9.7 GB.

## Disk

- Total `~/workspace/senses/`: 6.9 GB — `.venv` 1.8 GB, `ocr-venv` 1.4 GB,
  `cosy-venv` 1.2 GB, `models/` 2.7 GB (CosyVoice 2.5 GB), `CosyVoice/` 5 MB.
- Models: Whisper base 139 MB, Piper Arabic voice 61 MB, YOLOv8n 6.3 MB,
  PaddleOCR mobile 13 MB, CosyVoice-300M-SFT 2.5 GB.
- Exact installed versions: `requirements-installed.txt`,
  `requirements-ocr.txt`, `requirements-cosy.txt` (pip freeze).

## Local senses server (2026-12-23) — real local models, no Muse vision

`server/app.py` (stdlib HTTP, runs in `.venv`): YOLOv8n in-process +
PaddleOCR as a persistent worker subprocess (`server/ocr_worker.py`,
ocr-venv, JSON-lines pipe, model loaded once). Arabic RTL mobile UI at `/`:
explicit start/stop, front/back switch, continuous frames while running,
price label above each product. Prices come from OCR-read shelf tags only;
web prices are prepared search links (Google/Amazon/eBay/Walmart, Google DZ,
Amazon DE) marked unverified — never invented. Frames analyzed in memory,
never stored; results cached 60 s by image hash.

```sh
cd ~/workspace/senses
bin/serve.sh                  # http://127.0.0.1:8765 (this machine only)
bin/serve.sh --lan --https    # phone on same Wi-Fi; prints URL + token
```

Phone notes: browsers block camera on plain-http LAN, so `--https` uses a
self-signed cert (`server/certs/`, generated once) — accept the browser
warning once. `--lan` binds 0.0.0.0 and requires the printed random token.
This VM's LAN address is NAT (198.19.x.x), so a phone on home Wi-Fi cannot
reach it directly; run the server on a machine on the phone's network, or
tunnel it. Optional user service: `server/senses-server.service` (not enabled).

Measured latency (this VM, warm models, 960px frames, OCR on 640px copy):
bus.jpg 3.7 s (YOLO 113 ms + OCR 3.5 s), ocr-test.png 1.9 s,
synthetic shelf 4.2 s with 3 priced products labeled. YOLO alone is
~0.1–0.2 s; PaddleOCR dominates. Cache hits return in ~2 ms.
