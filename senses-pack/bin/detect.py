#!/usr/bin/env python3
import os, sys
os.environ.setdefault('YOLO_CONFIG_DIR', os.path.join(os.path.dirname(__file__),'..','.ultralytics'))
from ultralytics import YOLO
img=sys.argv[1] if len(sys.argv)>1 else 'samples/bus.jpg'
root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
m=YOLO(os.path.join(root,'models/yolov8n.pt'))
r=m(img, verbose=False)[0]
for b in r.boxes:
    print(r.names[int(b.cls)], round(float(b.conf),3), [round(x,1) for x in b.xyxy[0].tolist()])
