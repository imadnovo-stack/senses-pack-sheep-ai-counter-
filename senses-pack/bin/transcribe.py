#!/usr/bin/env python3
import os, sys, whisper
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
path=sys.argv[1]; lang=sys.argv[2] if len(sys.argv)>2 else None
m=whisper.load_model('base', download_root=os.path.join(root,'models/whisper'))
r=m.transcribe(path, language=lang, fp16=False)
print(r['text'].strip())
