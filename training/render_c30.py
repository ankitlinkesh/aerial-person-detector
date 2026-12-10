import cv2, time, json, sys, numpy as np
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
VID = r"data\droneshot.mp4"; OUT = r".\runs\video"
R = r".\runs"
MODELS = {"26n_vis": R + r"\vis_n_640\weights\best.pt", "26l_vis": R + r"\vis_l_640\weights\best.pt"}
IMGSZ = 1280; CONF = 0.30
if __name__ == "__main__":
    for name, w in MODELS.items():
        m = YOLO(w); cap = cv2.VideoCapture(VID); fps = cap.get(5); W, H = int(cap.get(3)), int(cap.get(4))
        wr = cv2.VideoWriter(OUT + "/c30_" + name + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        nxt = 0.0; i = 0; dets = []; ms = []; best = (0, None)
        while True:
            ok, f = cap.read()
            if not ok: break
            t = i / fps; i += 1
            if t + 1e-9 < nxt: continue
            nxt += 0.1
            t0 = time.perf_counter(); r = m.predict(f, imgsz=IMGSZ, conf=CONF, verbose=False, device=0)[0]; ms.append((time.perf_counter() - t0) * 1000)
            dets.append(len(r.boxes)); a = r.plot(); wr.write(a)
            if len(r.boxes) > best[0]: best = (len(r.boxes), a.copy())
        wr.release()
        if best[1] is not None: cv2.imwrite(OUT + "/c30_" + name + "_best.jpg", best[1])
        print(json.dumps(dict(model=name, conf=CONF, frames=len(dets), det_per_frame=round(sum(dets) / len(dets), 1), min=min(dets), max=max(dets), gpu_ms=round(float(np.mean(ms[1:])), 1))), flush=True)
