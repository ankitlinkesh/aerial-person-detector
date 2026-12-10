from ultralytics import YOLO
DATA=r".\datasets\visdrone_person\data.yaml"; RUNS=r".\runs"; CFG=r".\cfg"
def run(name,model):
    model.train(data=DATA,imgsz=640,epochs=40,batch=16,workers=6,patience=15,flipud=0.5,fliplr=0.5,close_mosaic=8,cache="ram",
                project=RUNS,name=name,exist_ok=True,seed=0,plots=False)
if __name__=="__main__":
    run("vis_n_640",YOLO("yolo26n.pt"))
    run("vis_p2p4_640",YOLO(CFG+r"\lite-p2p4.yaml").load("yolo26n.pt"))
