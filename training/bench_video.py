import cv2, time, json, sys, numpy as np
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
VID = r"data\droneshot.mp4"; OUT = r".\runs\video"
R = r".\runs"
MODELS = {"26n_vis": R + r"\vis_n_640\weights\best.pt", "26l_vis": R + r"\vis_l_640\weights\best.pt", "26l_tk": R + r"\tk_l_960\weights\best.pt"}
IMGSZ = 1280; CONF = 0.15

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

if __name__ == "__main__":
    cap = cv2.VideoCapture(VID); fps = cap.get(5); W, H = int(cap.get(3)), int(cap.get(4)); frames = []; nxt = 0.0; i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        t = i / fps; i += 1
        if t + 1e-9 < nxt: continue
        nxt += 0.1; frames.append(f)
    print("video", W, H, fps, "sampled frames", len(frames), flush=True)
    res = {}; boxes = {}
    for name, w in MODELS.items():
        m = YOLO(w); m.predict(frames[0], imgsz=IMGSZ, conf=CONF, verbose=False, device=0)
        wr = cv2.VideoWriter(f"{OUT}/bench_{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        ms = []; dets = []; confs = []; bx = []; best = (0, None)
        for f in frames:
            t0 = time.perf_counter(); r = m.predict(f, imgsz=IMGSZ, conf=CONF, verbose=False, device=0)[0]; ms.append((time.perf_counter() - t0) * 1000)
            c = r.boxes.conf.tolist(); dets.append(len(c)); confs += c; bx.append((r.boxes.xyxy.tolist(), c))
            a = r.plot(); wr.write(a)
            if len(c) > best[0]: best = (len(c), a.copy())
        wr.release(); boxes[name] = bx
        if best[1] is not None: cv2.imwrite(f"{OUT}/bench_{name}_best.jpg", best[1])
        # CPU latency (Pi-proxy only) on a few frames, 1 thread-limited by torch default
        m2 = YOLO(w); cms = []
        for f in frames[:6]:
            t0 = time.perf_counter(); m2.predict(f, imgsz=IMGSZ, conf=CONF, verbose=False, device="cpu"); cms.append((time.perf_counter() - t0) * 1000)
        res[name] = dict(frames=len(frames), det_per_frame=round(sum(dets) / len(frames), 2), frames_with_det=sum(1 for x in dets if x > 0),
                         conf_mean=round(sum(confs) / max(len(confs), 1), 3), n_conf_ge_0_4=sum(1 for c in confs if c >= 0.4), max_per_frame=max(dets),
                         gpu_ms=round(float(np.mean(ms[1:])), 1), laptop_cpu_ms=round(float(np.mean(cms[1:])), 0))
        print(name, json.dumps(res[name]), flush=True)
    # agreement at conf>=0.3, IoU>=0.3 (NOT accuracy: no ground truth exists for this video)
    for pa, pb in (("26n_vis", "26l_vis"), ("26l_vis", "26l_tk"), ("26n_vis", "26l_tk")):
        a, b = boxes[pa], boxes[pb]; na = nb = ma = mb = 0
        for (ba, ca), (bb, cb) in zip(a, b):
            A = [x for x, c in zip(ba, ca) if c >= 0.3]; B = [x for x, c in zip(bb, cb) if c >= 0.3]
            na += len(A); nb += len(B)
            ma += sum(1 for x in A if any(iou(x, y) >= 0.3 for y in B)); mb += sum(1 for y in B if any(iou(x, y) >= 0.3 for x in A))
        print("agreement conf>=0.3", pa, "boxes", na, "found by", pb, ma, "|", pb, "boxes", nb, "found by", pa, mb, flush=True)
