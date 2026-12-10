from ultralytics import YOLO
DATA = r".\datasets\icg_person_s16\data.yaml"
RUNS = r".\runs"
def run(name, model):
    model.train(data=DATA, imgsz=640, epochs=100, batch=16, workers=4, patience=30,
                flipud=0.5, fliplr=0.5, close_mosaic=15, cache="ram",
                project=RUNS, name=name, exist_ok=True, seed=0, plots=False)
if __name__ == "__main__":
    run("icg_n_640", YOLO("yolo26n.pt"))
    run("icg_lite_640", YOLO(r".\cfg\lite-p2p4.yaml").load("yolo26n.pt"))
