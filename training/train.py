import sys
from ultralytics import YOLO
if __name__ == "__main__":
    cand, ep = sys.argv[1], int(sys.argv[2])
    if cand == "lite":
        model = YOLO(r".\cfg\lite-p2p4.yaml").load("yolo26n.pt")
    else:
        model = YOLO(f"yolo26{cand}.pt")
    model.train(data=r"datasets\yolo_person\data.yaml",
                imgsz=640, epochs=ep, batch=16, workers=6, flipud=0.5, fliplr=0.5,
                close_mosaic=max(1, ep // 6), project=r".\runs",
                name=f"{cand}_test{ep}", exist_ok=True, seed=0, plots=False)