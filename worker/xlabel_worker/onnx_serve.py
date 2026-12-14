"""ONNX-only prediction process. Shares the desktop worker protocol."""

import json
import sys
from pathlib import Path

from .image_io import load_image
from .protocol import emit


def onnx_pred(model, img, conf: float, use=None) -> dict:
    """ONNX 模型的结果换成 pred 行的格式（boxes / polys / poses / tags）；use：只要这些类别（None 表示全要）"""
    boxes, polys, poses, tags = [], [], [], []
    for d in model.predict_full(img, conf):
        c, s = d["cls"], round(d["score"], 4)
        if use is not None and c not in use:
            continue
        if "box" not in d:
            tags.append([c, s])
            continue
        x0, y0, x1, y1 = d["box"]
        box = [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]
        boxes.append(box + [c, s])
        if d.get("polygon"):
            polys.append([c, s] + [round(v, 1) for v in d["polygon"]])
        if "keypoints" in d:
            kp = d["keypoints"]
            poses.append([c, s] + box + [round(v, 1) if j % 3 < 2 else int(v) for j, v in enumerate(kp)])
    return {"boxes": boxes, "polys": polys, "poses": poses, "tags": tags}



def run():
    from .onnx_model import load

    cache_key = None
    model = None
    info = {}
    for line in sys.stdin:
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "quit":
                return
            if cmd != "predict":
                raise ValueError(f"Unsupported ONNX worker command: {cmd}")
            path = Path(req["weights"])
            key = (path, path.stat().st_mtime_ns, path.with_suffix(".json").stat().st_mtime_ns)
            if key != cache_key:
                model, info = load(path)
                cache_key = key
            confidence = float(req.get("conf", 0.3))
            for item in req["images"]:
                try:
                    image = load_image(Path(item["path"]))
                    emit("pred", id=item["id"], **onnx_pred(model, image, confidence, info.get("use")))
                except Exception as error:
                    emit("pred", id=item["id"], boxes=[], polys=[], poses=[], tags=[], error=str(error))
            emit("done", count=len(req["images"]), classes=info.get("classes", []), task=model.task)
        except Exception as error:
            emit("error", msg=str(error))
