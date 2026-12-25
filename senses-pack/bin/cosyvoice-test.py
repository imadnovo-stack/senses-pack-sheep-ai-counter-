#!/usr/bin/env python3
"""CosyVoice-300M-SFT CPU test: English SFT voice -> wav.
Usage: cosy-venv/bin/python bin/cosyvoice-test.py [text] [speaker] [out.wav]
Speakers include 英文女 / 英文男 / 中文女 / 中文男 (no Arabic SFT speaker).
"""
import os
import resource
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "CosyVoice"))
sys.path.append(os.path.join(BASE, "CosyVoice", "third_party", "Matcha-TTS"))
os.chdir(os.path.join(BASE, "CosyVoice"))

t = time.time()
from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402
import soundfile as sf  # noqa: E402

text = sys.argv[1] if len(sys.argv) > 1 else "Hello Imad, this is CosyVoice on CPU."
speaker = sys.argv[2] if len(sys.argv) > 2 else "英文女"
out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(BASE, "output", "cosyvoice-test.wav")

m = AutoModel(model_dir=os.path.join(BASE, "models", "CosyVoice-300M-SFT"))
print("loaded sec", round(time.time() - t, 1), "spks", m.list_available_spks(),
      "peak MB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)
for i, j in enumerate(m.inference_sft(text, speaker, stream=False)):
    sf.write(out, j["tts_speech"].numpy().T, m.sample_rate)
    print("saved", out, tuple(j["tts_speech"].shape), "sr", m.sample_rate)
print("total sec", round(time.time() - t, 1),
      "peak MB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
