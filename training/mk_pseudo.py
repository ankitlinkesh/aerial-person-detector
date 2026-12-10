import cv2, os, random, shutil, sys
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
VID = r"data\droneshot.mp4"; D = r".\datasets\night_pseudo"
T = r".\runs\vis_l_640\weights\best.pt"; CONF = 0.50; SPLIT_S = 6.0
VIS = r".\datasets\visdrone_person"
if __name__ == "__main__":
    for s in ("train", "val"):
        os.makedirs(f"{D}/images/{s}", exist_ok=True); os.makedirs(f"{D}/labels/{s}", exist_ok=True)
    m = YOLO(T); cap = cv2.VideoCapture(VID); fps = cap.get(5); n_tr = n_va = b_tr = b_va = 0; i = 0; nxt_val = 0.0
    print("fps", fps, "frames", cap.get(7), "dur", cap.get(7) / fps, flush=True)
    while True:
        ok, f = cap.read()
        if not ok: break
        t = i / fps; i += 1
        if t < SPLIT_S:                       # holdout: first 6 s, sampled at 10 fps
            if t + 1e-9 < nxt_val: continue
            nxt_val += 0.1; s = "val"
        else: s = "train"                      # after 6 s: every frame
        r = m.predict(f, imgsz=1280, conf=CONF, verbose=False, device=0)[0]
        name = f"night_{i:05d}"; cv2.imwrite(f"{D}/images/{s}/{name}.jpg", f)
        lines = ["0 %.6f %.6f %.6f %.6f" % tuple(b) for b in r.boxes.xywhn.tolist()]
        open(f"{D}/labels/{s}/{name}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
        if s == "val": n_va += 1; b_va += len(lines)
        else: n_tr += 1; b_tr += len(lines)
    print("night train imgs", n_tr, "boxes", b_tr, "| val imgs", n_va, "boxes", b_va, flush=True)
    # replay subset of VisDrone so the student does not forget its general person detector
    random.seed(0); fs = sorted(os.listdir(f"{VIS}/images/train")); pick = random.sample(fs, 600)
    for fn in pick:
        shutil.copy(f"{VIS}/images/train/{fn}", f"{D}/images/train/vis_{fn}")
        shutil.copy(f"{VIS}/labels/train/{os.path.splitext(fn)[0]}.txt", f"{D}/labels/train/vis_{os.path.splitext(fn)[0]}.txt")
    open(f"{D}/data.yaml", "w").write("path: " + D.replace("\\", "/") + "\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    print("done; train total", len(os.listdir(f"{D}/images/train")), flush=True)
