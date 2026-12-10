import sys
from ultralytics import YOLO
for name in ["yolo11n-seg.pt", "yolo11n-pose.pt"]:
    m = YOLO(name)
    p = m.export(format="tflite", imgsz=480)
    print("EXPORTED", p)
