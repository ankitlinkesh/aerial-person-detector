from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops
for n,c in [("yolo26n (P3-P5)","yolo26n.yaml"),("lite-p2p4","cfg/lite-p2p4.yaml"),("lite-p3 (w0.25)","cfg/lite-p3.yaml"),("lite-p3w (w0.5)","cfg/lite-p3w.yaml")]:
    m=DetectionModel(c,nc=1,verbose=False); p=sum(x.numel() for x in m.parameters())
    print(f"{n:20s} params={p/1e6:.2f}M GFLOPs@640={get_flops(m,640):.2f} strides={m.stride.tolist()}")