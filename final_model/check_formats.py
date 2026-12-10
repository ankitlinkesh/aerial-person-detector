import cv2, sys
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D = r".\final_model"
if __name__ == "__main__":
    c = cv2.VideoCapture(r"data\droneshot.mp4"); c.set(1, 150); ok, f = c.read()
    for n, p in (("pt", D + r"\person_26n.pt"), ("onnx", D + r"\person_26n_1280x736.onnx"), ("ncnn", D + r"\person_26n_ncnn_model")):
        r = YOLO(p, task="detect").predict(f, imgsz=(1280, 736), conf=0.30, verbose=False, device="cpu")[0]
        print(n, "boxes at conf 0.30:", len(r.boxes), flush=True)
