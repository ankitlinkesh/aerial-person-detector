from ultralytics import YOLO
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
D = r".\datasets\night_pseudo\data.yaml"; R = r".\runs"
if __name__ == "__main__":
    for n, w in (("26n baseline (vis_n_640)", R + r"\vis_n_640\weights\best.pt"), ("26n night-student 10 ep", R + r"\night_n_1280\weights\best.pt"), ("26n night-student +15 best (ep5)", R + r"\night_n_1280_b\weights\best.pt"), ("26n night-student +15 last (ep15)", R + r"\night_n_1280_b\weights\last.pt")):
        r = YOLO(w).val(data=D, imgsz=1280, batch=4, conf=0.001, plots=False, verbose=False, device=0)
        print(n, "P %.3f R %.3f mAP50 %.3f mAP50-95 %.3f" % (r.box.mp, r.box.mr, r.box.map50, r.box.map), flush=True)
