from ultralytics import YOLO
if __name__ == "__main__":
    YOLO(r".\runs\vis_p2p4_640\weights\last.pt").train(resume=True, batch=8)