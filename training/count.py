import sys
from ultralytics.nn.tasks import DetectionModel
rows=[("yolo26n (P3-P5)","yolo26n.yaml"),("yolo26s (P3-P5)","yolo26s.yaml"),("yolo26n-p2 (P2-P5)","yolo26n-p2.yaml"),
      ("lite-p2p4 n","cfg/lite-p2p4.yaml"),("lite-p2p4 t (max_ch 256)","cfg/lite-p2p4t.yaml")]
import copy
for name,c in rows:
    m=DetectionModel(c,nc=1,verbose=False)
    p=sum(x.numel() for x in m.parameters())
    from ultralytics.utils.torch_utils import get_flops
    print(f"{name:28s} params={p/1e6:.2f}M  GFLOPs@320={get_flops(m,320):.2f}  @640={get_flops(m,640):.2f}")