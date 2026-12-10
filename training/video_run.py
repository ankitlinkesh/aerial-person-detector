import cv2,time,json,sys
from ultralytics import YOLO
VID=r"data\droneshot.mp4"; OUT=r".\runs\video"
MODELS={"yolo26n":r".\runs\icg_n_640\weights\best.pt",
        "lite_p2":r".\runs\icg_lite_640\weights\best.pt"}
IMGSZ=1280; CONF=0.15
if __name__=="__main__":
    for name,w in MODELS.items():
        m=YOLO(w); cap=cv2.VideoCapture(VID); fps=cap.get(5); W,H=int(cap.get(3)),int(cap.get(4))
        wr=cv2.VideoWriter(f"{OUT}\\{name}_{IMGSZ}_c{CONF}.mp4",cv2.VideoWriter_fourcc(*"mp4v"),10,(W,H))
        m.predict(cv2.cvtColor(cv2.cvtColor(cap.read()[1],cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR),imgsz=IMGSZ,conf=CONF,verbose=False,device=0)
        cap.set(cv2.CAP_PROP_POS_FRAMES,0); nxt=0.0; i=0; n=0; dets=[]; confs=[]; ms=[]; best=(0,None)
        while True:
            ok,f=cap.read()
            if not ok: break
            t=i/fps; i+=1
            if t+1e-9<nxt: continue
            nxt+=0.1
            t0=time.perf_counter(); r=m.predict(f,imgsz=IMGSZ,conf=CONF,verbose=False,device=0)[0]; ms.append((time.perf_counter()-t0)*1000)
            c=r.boxes.conf.tolist(); dets.append(len(c)); confs+=c; n+=1
            a=r.plot(); wr.write(a)
            if len(c)>best[0]: best=(len(c),a.copy())
        wr.release()
        if best[1] is not None: cv2.imwrite(f"{OUT}\\{name}_best_frame.jpg",best[1])
        res=dict(model=name,imgsz=IMGSZ,conf=CONF,frames=n,det_total=sum(dets),det_per_frame=round(sum(dets)/max(n,1),2),frames_with_det=sum(1 for x in dets if x>0),
                 conf_mean=round(sum(confs)/max(len(confs),1),3),conf_max=round(max(confs),3) if confs else 0,gpu_ms_mean=round(sum(ms)/len(ms),1),max_per_frame=max(dets))
        print(json.dumps(res),flush=True)