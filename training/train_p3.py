from ultralytics import YOLO
if __name__ == "__main__":
    m = YOLO(r".\cfg\lite-p3.yaml").load("yolo26n.pt")
    m.train(data=r".\datasets\icg_person_s16\data.yaml", imgsz=640, epochs=100, batch=16,
            workers=4, patience=30, flipud=0.5, fliplr=0.5, close_mosaic=15, cache="ram",
            project=r".\runs", name="icg_lite_p3_640", exist_ok=True, seed=0, plots=False)