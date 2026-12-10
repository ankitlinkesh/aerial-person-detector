from ultralytics import YOLO

def make_overfit_stop(patience_loss=10):
    state = {"best": float("inf"), "bad": 0}
    def cb(trainer):
        m = trainer.metrics
        v = m.get("val/box_loss", 0) + m.get("val/cls_loss", 0)
        if v < state["best"] - 1e-4:
            state["best"], state["bad"] = v, 0
        else:
            state["bad"] += 1
        if state["bad"] >= patience_loss:
            print(f"OVERFIT STOP: val loss has not improved for {patience_loss} epochs (best {state['best']:.3f}, now {v:.3f})", flush=True)
            trainer.stop = True
    return cb

if __name__ == "__main__":
    m = YOLO(r".\runs\vis_n_640\weights\last.pt")
    m.add_callback("on_fit_epoch_end", make_overfit_stop(10))
    m.train(data=r".\datasets\visdrone_person\data.yaml", imgsz=640, epochs=60, batch=16,
            workers=6, patience=100, flipud=0.5, fliplr=0.5, close_mosaic=10, cache="ram",
            project=r".\runs", name="vis_n_640_cont60", exist_ok=True, seed=0, plots=False)