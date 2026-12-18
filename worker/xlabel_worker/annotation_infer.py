"""CPU inference for semantic masks and PaddleOCR CTC annotations."""

from pathlib import Path

import cv2
import numpy as np
import yaml

from .image_io import load_image
from .onnx_decode import OnnxModel, session
from .protocol import emit


def encode_mask(labels):
    values = np.asarray(labels).ravel()
    boundaries = np.r_[0, np.flatnonzero(values[:-1] != values[1:]) + 1, values.size]
    return np.column_stack((values[boundaries[:-1]], np.diff(boundaries))).tolist()


class Semantic:
    """Single-input NCHW images and NCHW scores or integer class maps."""

    def __init__(self, config):
        self.model = session(config["model"], use_gpu=False)
        self.input, = self.model.get_inputs()
        shape = self.input.shape
        if self.input.type != "tensor(float)" or len(shape) != 4 or (isinstance(shape[1], int) and shape[1] != 3):
            raise ValueError("Semantic ONNX expects a float NCHW image with three channels.")
        self.width = self.input.shape[3] if isinstance(self.input.shape[3], int) else config["size"]
        self.height = self.input.shape[2] if isinstance(self.input.shape[2], int) else config["size"]
        self.classes = len(config["classes"]) + 1  # index 0 is background
        self.normalization = config["normalization"]

    def predict(self, image):
        rgb = cv2.resize(np.asarray(image), (self.width, self.height)).astype(np.float32) / 255
        if self.normalization == "imagenet":
            rgb = (rgb - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        output = self.model.run(None, {self.input.name: rgb.transpose(2, 0, 1)[None]})[0]
        if output.ndim == 4 and output.shape[:2] == (1, self.classes):
            labels = output[0].argmax(0)
        elif output.ndim == 3 and output.shape[0] == 1 and np.issubdtype(output.dtype, np.integer):
            labels = output[0]
        else:
            raise ValueError("Expected [1,C,H,W] scores (including background) or an integer [1,H,W] mask.")
        if labels.min() < 0 or labels.max() >= self.classes:
            raise ValueError("The model returned a class index outside the configured class list.")
        labels = cv2.resize(labels.astype(np.uint8), image.size, interpolation=cv2.INTER_NEAREST)
        return [{"type": "mask", "data": encode_mask(labels)}]


def read_dictionary(path):
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in (".yaml", ".yml"):
        document = yaml.safe_load(raw)
        if not isinstance(document, dict):
            raise ValueError("OCR dictionary YAML must contain character_dict.")
        chars = document.get("character_dict")
        use_space = document.get("use_space_char", True)
    else:
        chars = raw.splitlines()
        use_space = True
    if not isinstance(chars, list) or not chars or any(not isinstance(c, str) or not c or "\n" in c or "\r" in c for c in chars):
        raise ValueError("OCR dictionary requires one non-empty string per class.")
    if not isinstance(use_space, bool):
        raise ValueError("use_space_char must be a boolean.")
    return [""] + chars + ([" "] if use_space else [])


def ordered_quad(points):
    points = sorted(points, key=lambda point: point[0])
    lt, lb = sorted(points[:2], key=lambda point: point[1])
    rt, rb = sorted(points[2:], key=lambda point: point[1])
    return np.array([lt, rt, rb, lb], dtype=np.float32)


def crop_quad(image, points):
    w = max(2, round(max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3]))) + 1)
    h = max(2, round(max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2]))) + 1)
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(points, target), (w, h), borderMode=cv2.BORDER_REPLICATE)


class OcrRecognizer:
    """CTC recognition for an already oriented text image."""

    def __init__(self, config):
        self.rec = session(config["model"], use_gpu=False)
        self.input, = self.rec.get_inputs()
        if self.input.type != "tensor(float)" or len(self.input.shape) != 4:
            raise ValueError("OCR recognition expects a float NCHW input.")
        self.chars = read_dictionary(config["dictionary"])
        self.height = self.input.shape[2] if isinstance(self.input.shape[2], int) else config["height"]
        self.width = self.input.shape[3] if isinstance(self.input.shape[3], int) else config["size"]
        self.fixed_width = isinstance(self.input.shape[3], int)

    def recognize(self, image):
        height, width = image.shape[:2]
        resized_width = int(np.ceil(width * self.height / height))
        input_width = self.width if self.fixed_width else max(self.width, min(resized_width, 4096))
        resized_width = min(resized_width, input_width)
        resized = cv2.resize(image, (resized_width, self.height)).astype(np.float32)
        data = np.zeros((1, 3, self.height, input_width), dtype=np.float32)
        data[0, :, :, :resized_width] = (resized.transpose(2, 0, 1) / 255 - .5) / .5
        result = self.rec.run(None, {self.input.name: data})[0]
        if result.ndim != 3 or result.shape[0] != 1 or result.shape[-1] != len(self.chars):
            raise ValueError("Recognition output and character dictionary do not match.")
        sequence = result[0].argmax(axis=1)
        # CTC merges adjacent equal classes before removing blank.
        indices = [i for i, c in enumerate(sequence) if c and (i == 0 or c != sequence[i - 1])]
        text = "".join(self.chars[sequence[i]] for i in indices)
        return text, float(result[0, indices, sequence[indices]].mean()) if indices else 0.0


class Ocr(OcrRecognizer):
    """Whole-image, DB or YOLO localization followed by CTC recognition."""

    def __init__(self, config):
        super().__init__(config)
        detector = config.get("detector")
        self.mode = config.get("detector_type") or ("db" if detector else "whole")
        self.det = None
        self.det_conf = config.get("detector_confidence", .25)
        if self.mode == "db":
            self.det = session(detector, use_gpu=False)
        elif self.mode in ("yolo_detect", "yolo_segment"):
            self.det = OnnxModel(detector, use_gpu=False)
            expected = "segment" if self.mode == "yolo_segment" else "detect"
            if self.det.kind not in ("yolov8", "yolov5", "yolox", "yolo_e2e") or self.det.task != expected:
                raise ValueError(f"Expected a YOLO {expected} ONNX model for OCR localization.")
        elif self.mode != "whole":
            raise ValueError(f"Unsupported OCR localization method: {self.mode}")

    def db_boxes(self, bgr):
        h, w = bgr.shape[:2]
        inp, = self.det.get_inputs()
        if inp.type != "tensor(float)" or len(inp.shape) != 4:
            raise ValueError("OCR detection expects a float NCHW input.")
        scale = min(1, 960 / max(w, h))
        dh = inp.shape[2] if isinstance(inp.shape[2], int) else max(32, round(h * scale / 32) * 32)
        dw = inp.shape[3] if isinstance(inp.shape[3], int) else max(32, round(w * scale / 32) * 32)
        im = cv2.resize(bgr, (dw, dh)).astype(np.float32) / 255
        im = (im - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        output = self.det.run(None, {inp.name: im.transpose(2, 0, 1)[None]})[0]
        if output.ndim != 4 or output.shape[:2] != (1, 1):
            raise ValueError("OCR detection expects a DB probability map [1,1,H,W].")
        prob = output[0, 0]
        contours, _ = cv2.findContours((prob > .3).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:1000]:
            center, size, angle = cv2.minAreaRect(contour)
            if min(size) < 3:
                continue
            mask = np.zeros_like(prob, dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 1, -1)
            if cv2.mean(prob, mask=mask)[0] < .6:
                continue
            padding = min(size) * .55
            points = ordered_quad(cv2.boxPoints((center, (size[0] + padding, size[1] + padding), angle)))
            points *= np.array([w / prob.shape[1], h / prob.shape[0]], np.float32)
            points = np.clip(points, 0, [w - 1, h - 1]).astype(np.float32)
            boxes.append(points)
        return sorted(boxes, key=lambda points: (points[:, 1].min(), points[:, 0].min()))

    def yolo_boxes(self, rgb):
        h, w = rgb.shape[:2]
        segment = self.mode == "yolo_segment"
        boxes = []
        for hit in self.det.predict(rgb, self.det_conf, mask_quad=segment):
            if segment:
                quad = hit.get("quad")
                if not quad:
                    continue
                # boxPoints emits cyclic vertices. Start at the top-left and
                # keep the long side horizontal in the rectified OCR crop.
                points = np.float32(quad).reshape(4, 2)
                points = np.roll(points, -int(points.sum(axis=1).argmin()), axis=0)
                if np.linalg.norm(points[1] - points[0]) < np.linalg.norm(points[3] - points[0]):
                    dx, dy = points[2] - points[1]
                    forward = dx > 0 if abs(dx) > 1e-3 else dy > 0
                    points = np.roll(points, -1 if forward else 1, axis=0)
            else:
                x0, y0, x1, y1 = hit["box"]
                # YOLO right/bottom coordinates are exclusive image edges.
                points = np.float32([
                    [np.floor(x0), np.floor(y0)], [np.ceil(x1) - 1, np.floor(y0)],
                    [np.ceil(x1) - 1, np.ceil(y1) - 1], [np.floor(x0), np.ceil(y1) - 1],
                ])
            points = np.clip(points, 0, [w - 1, h - 1]).astype(np.float32)
            if cv2.isContourConvex(points) and abs(cv2.contourArea(points)) >= 1:
                boxes.append(points)
        return sorted(boxes, key=lambda points: (points[:, 1].min(), points[:, 0].min()))

    def predict(self, image):
        rgb = np.asarray(image)
        bgr = rgb[:, :, ::-1].copy()
        h, w = bgr.shape[:2]
        if self.mode == "whole":
            boxes = [np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])]
        elif self.mode == "db":
            boxes = self.db_boxes(bgr)
        else:
            boxes = self.yolo_boxes(rgb)
        anns = []
        for points in boxes:
            text, score = self.recognize(bgr if self.mode == "whole" else crop_quad(bgr, points))
            anns.append({"type": "ocr", "score": score, "data": {
                "points": points.tolist(), "transcription": text, "difficult": False,
            }})
        return anns


def run(request):
    config = request["model"]
    if request["task"] == "ocr-recognize-crop":
        rgb = np.asarray(load_image(Path(request["crop"])))
        text, _ = OcrRecognizer(config).recognize(rgb[:, :, ::-1].copy())
        emit("ocr-text", text=text)
        return
    model = Semantic(config) if request["task"] == "semantic" else Ocr(config)
    for item in request["images"]:
        try:
            result = model.predict(load_image(Path(item["path"])))
            emit("annotations", id=item["id"], annotations=result)
        except Exception as error:
            emit("image-error", id=item["id"], msg=str(error))
    emit("done")
