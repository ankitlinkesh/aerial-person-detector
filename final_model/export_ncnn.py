import shutil, sys, os
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if __name__ == "__main__":
    p = YOLO(r".\final_model\person_26n.pt").export(format="ncnn", imgsz=(1280, 736), half=False)
    print("EXPORT_DIR", p, flush=True)
    dst = r".\final_model\person_26n_ncnn_1280x736"
    shutil.rmtree(dst, ignore_errors=True); shutil.copytree(str(p), dst)
    print(sorted(os.listdir(dst)))
