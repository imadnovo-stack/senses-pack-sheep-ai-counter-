#!/usr/bin/env python3
import sys, soundfile as sf, torch
from silero_vad import load_silero_vad, get_speech_timestamps
path=sys.argv[1]
data,sr=sf.read(path,dtype='float32')
if sr!=16000: raise SystemExit('Resample to 16000 Hz mono first: ffmpeg -i in.wav -ar 16000 -ac 1 out.wav')
if data.ndim>1: data=data[:,0]
model=load_silero_vad(onnx=True)
print(get_speech_timestamps(torch.from_numpy(data),model,sampling_rate=16000,return_seconds=True))
