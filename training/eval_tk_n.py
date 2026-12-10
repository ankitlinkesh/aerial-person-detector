import cv2, sys, numpy as np
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
R = r".\runs"; D = r".\datasets\night_pseudo\data.yaml"; VID = r"data\droneshot.mp4"
M = {"26n VisDrone (vis_n_640)": R + r"\vis_n_640\weights\best.pt", "26n night student (kept)": R + r"\night_n_1280\weights\best.pt", "26n AerialSet-B (tk_n_960)": R + r"\tk_n_960\weights\best.pt"}
if __name__ == "__main__":
    cap = cv2.VideoCapture(VID); fps = cap.get(5); fr = []; nxt = 0.0; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t = i / fps; i += 1
        if t + 1e-9 < nxt: continue
        nxt += 0.1; fr.append(f)
    for n, w in M.items():
        m = YOLO(w); c = [len(m.predict(f, imgsz=1280, conf=0.30, verbose=False, device=0)[0].boxes) for f in fr]
        r = YOLO(w).val(data=D, imgsz=1280, batch=4, conf=0.001, plots=False, verbose=False, device=0)
        print(n, "| det/frame@0.30 %.1f (min %d max %d) | holdout mAP50 %.3f mAP50-95 %.3f" % (np.mean(c), min(c), max(c), r.box.map50, r.box.map), flush=True)
