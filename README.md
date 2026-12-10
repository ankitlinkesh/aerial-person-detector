# Aerial Person Detector

Single-class YOLO26n that finds people in top-down drone footage, including night footage where a person is about 12 to 25 pixels tall.

## Detector accuracy

| Model | VisDrone (people) mAP50 |
|---|---|
| YOLO26n trained on VisDrone | 0.510 |
| YOLO26l teacher trained on VisDrone | 0.670 |

The shipped model (`final_model/person_26n.pt`) is the YOLO26n above, fine-tuned for 10 epochs on teacher pseudo-labels from a night clip. **Its night accuracy has not been measured against hand labels.**

What did not work: fine-tuning one dataset after another (the model forgot night players), custom P2-P4 and P3-only heads (no gain over stock YOLO26n), and more epochs on the small pseudo-label set (overfitting).

## Run

```bash
pip install ultralytics
yolo predict model=final_model/person_26n.pt source=your_video.mp4 imgsz=1280 conf=0.30
```

Training scripts in `training/` are research code, kept as used. Run them from the repository root and edit the data paths at the top. Datasets and footage are not included.

## Licences

Weights are built with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0). Training used [VisDrone](https://github.com/VisDrone/VisDrone-Dataset), which has its own terms.

## Samples

Click a picture to open the file.

**Night model (YOLO26n) on the night clip**

<a href="samples/student_c50_26n_night_student.mp4"><img src="samples/previews/student_c50_26n_night_student.jpg" width="320" alt="Night model (YOLO26n) on the night clip"></a>

**YOLO26n trained on VisDrone only, conf 0.50**

<a href="samples/c50_26n_vis.mp4"><img src="samples/previews/c50_26n_vis.jpg" width="320" alt="YOLO26n trained on VisDrone only, conf 0.50"></a>

**YOLO26l teacher, conf 0.50**

<a href="samples/c50_26l_vis.mp4"><img src="samples/previews/c50_26l_vis.jpg" width="320" alt="YOLO26l teacher, conf 0.50"></a>

**YOLO26n trained on VisDrone only, conf 0.30**

<a href="samples/c30_26n_vis.mp4"><img src="samples/previews/c30_26n_vis.jpg" width="320" alt="YOLO26n trained on VisDrone only, conf 0.30"></a>

**Night model at 1280**

<a href="samples/annot_1280.mp4"><img src="samples/previews/annot_1280.jpg" width="320" alt="Night model at 1280"></a>

**Night model at 640**

<a href="samples/annot_640.mp4"><img src="samples/previews/annot_640.jpg" width="320" alt="Night model at 640"></a>

**YOLO26n training curves**

<a href="samples/yolo26n_training_graphs.png"><img src="samples/previews/yolo26n_training_graphs.jpg" width="640" alt="YOLO26n training curves"></a>
