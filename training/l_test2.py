import cv2,time
from ultralytics import YOLO
VID=r"data\droneshot.mp4"
m=YOLO("yolo26l.pt")
cap=cv2.VideoCapture(VID); frames=[]
for idx in (20,120,240):
    cap.set(cv2.CAP_PROP_POS_FRAMES,idx); ok,f=cap.read(); frames.append(f)
def tiled(f,scale=3.0,tile=640,ov=0.25,conf=0.1):
    f=cv2.cvtColor(cv2.merge([cv2.createCLAHE(3.0,(8,8)).apply(c) for c in cv2.split(f)]),cv2.COLOR_BGR2RGB)[:,:,::-1].copy(); f=(255*((f/255.0)**0.6)).astype("uint8"); up=cv2.resize(f,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC); H,W=up.shape[:2]; st=int(tile*(1-ov)); out=[]
    for y in list(range(0,max(H-tile,0)+1,st))+([H-tile] if H>tile and (H-tile)%st else []):
        for x in list(range(0,max(W-tile,0)+1,st))+([W-tile] if W>tile and (W-tile)%st else []):
            r=m.predict(up[y:y+tile,x:x+tile],imgsz=tile,conf=conf,classes=[0],verbose=False,device=0)[0]
            for b,c in zip(r.boxes.xyxy.tolist(),r.boxes.conf.tolist()): out.append(((b[0]+x)/scale,(b[1]+y)/scale,(b[2]+x)/scale,(b[3]+y)/scale,c))
    return out
res=[]
for f in frames:
    full=m.predict(f,imgsz=1280,conf=0.15,classes=[0],verbose=False,device=0)[0].boxes
    t0=time.time(); tl=tiled(f); dt=time.time()-t0
    print("full-frame dets:",len(full),"| tiled dets (before NMS):",len(tl),"| tiled time %.2fs"%dt,flush=True)
    a=f.copy()
    for x1,y1,x2,y2,c in tl: cv2.rectangle(a,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,255),2)
    res.append(cv2.resize(a,(540,960)))
cv2.imwrite(r".\l_test2.jpg",cv2.hconcat(res))