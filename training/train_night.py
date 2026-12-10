from ultralytics import YOLO
if __name__ == "__main__":
    m = YOLO(r".\runs\vis_n_640\weights\best.pt")
    m.train(data=r".\datasets\night_pseudo\data.yaml", imgsz=1280, epochs=10, batch=4, workers=2, device=0,
            patience=100, flipud=0.5, fliplr=0.5, close_mosaic=0, cache=False, project=r".\runs",
            name="night_n_1280", exist_ok=True, seed=0, plots=False)
