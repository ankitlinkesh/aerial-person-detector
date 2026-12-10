from ultralytics import YOLO
if __name__ == "__main__":
    m = YOLO(r".\runs\vis_n_640\weights\best.pt")
    m.train(data=r".\datasets\aerial_b_person\data.yaml", imgsz=960, epochs=10, batch=8, workers=2, device=0,
            patience=100, flipud=0.5, fliplr=0.5, close_mosaic=0, cache=False, project=r".\runs",
            name="tk_n_960", exist_ok=True, seed=0, plots=False)
