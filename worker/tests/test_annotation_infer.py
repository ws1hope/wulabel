"""ONNX-based annotation inference needs neither torch nor torchvision."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("onnx", "onnxruntime", "cv2", "yaml")),
    "requires ONNX test dependencies",
)
class AnnotationInferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image = self.root / "image.png"
        Image.new("RGB", (32, 24), "white").save(self.image)

    def model(self, name, shape, outputs, metadata=None):
        import onnx
        from onnx import helper, numpy_helper, TensorProto

        inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)
        nodes = []
        info = []
        for key, arr in outputs.items():
            tensor = numpy_helper.from_array(arr)
            nodes.append(helper.make_node("Constant", [], [key], value=tensor))
            info.append(helper.make_tensor_value_info(key, tensor.data_type, list(arr.shape)))
        graph = helper.make_graph(nodes, name, [inp], info)
        model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
        if metadata:
            helper.set_model_props(model, metadata)
        path = self.root / f"{name}.onnx"
        onnx.save(model, path)
        return path

    def call(self, command, args=(), request=None):
        # Block training imports even on machines with torch installed.
        script = """import builtins, runpy
original = builtins.__import__
def inspect(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'torchvision'}:
        raise RuntimeError('training package imported')
    return original(name, *args, **kwargs)
builtins.__import__ = inspect
runpy.run_module('xlabel_worker', run_name='__main__')
"""
        result = subprocess.run(
            [sys.executable, "-c", script, command, *map(str, args)],
            input=request, text=True, encoding="utf8", capture_output=True, timeout=30, check=True,
        )
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_detection_and_instance_segmentation(self):
        for segmented in (False, True):
            with self.subTest(segmented=segmented):
                results = {
                    "boxes": np.array([[4, 4, 20, 20]], np.float32),
                    "labels": np.array([1], np.int64),
                    "scores": np.array([0.9], np.float32),
                }
                if segmented:
                    mask = np.zeros((1, 1, 32, 32), np.float32)
                    mask[0, 0, 4:20, 4:20] = 1
                    results["masks"] = mask
                path = self.model(f"wulabel-{segmented}", [1, 3, 32, 32], results)
                task = "segment" if segmented else "detect"
                path.with_suffix(".json").write_text(json.dumps({
                    "kind": "wulabel", "task": task, "classes": ["object"], "imgSize": 32,
                }))
                info = self.call("onnx-info", [path])
                self.assertEqual(info[0]["task"], task)
                request = json.dumps({"cmd": "predict", "weights": str(path), "images": [{"id": 1, "path": str(self.image)}]})
                pred, done = self.call("serve-onnx", request=request + "\n")
                self.assertEqual(len(pred["boxes"]), 1)
                self.assertEqual(bool(pred["polys"]), segmented)
                self.assertEqual(done["classes"], ["object"])

    def test_ocr_localizes_with_yolo_detection_and_instance_masks(self):
        from unittest.mock import Mock
        import cv2
        from xlabel_worker.annotation_infer import Ocr

        probs = np.eye(3, dtype=np.float32)[[1, 0, 1]][None]
        recognizer = self.model("recognizer", [1, 3, 48, 320], {"probs": probs})
        dictionary = self.root / "chars.txt"
        dictionary.write_text("字\n", encoding="utf8")
        config = {
            "model": str(recognizer), "dictionary": str(dictionary), "size": 320,
            "height": 48, "detector_confidence": .85,
        }
        rgb = np.zeros((32, 48, 3), np.uint8)
        rgb[2:30, 6:42, 0] = 255
        image = Image.fromarray(rgb)
        image.save(self.image)

        cases = [("raw", False), ("raw", True), ("e2e", False), ("e2e", True),
                 ("legacy", False), ("legacy", True)]
        for layout, segment in cases:
            with self.subTest(layout=layout, segment=segment):
                mode = "yolo_segment" if segment else "yolo_detect"
                metadata = None
                if layout == "raw":
                    predictions = np.zeros((1, 5 + segment, 64), np.float32)
                    predictions[0, :5, 0] = [24, 16, 36, 28, .92]
                    predictions[0, :5, 1] = [3, 5, 4, 4, .70]
                    if segment:
                        predictions[0, 5, 0] = 1
                else:
                    predictions = np.zeros((1, 64, 6 + segment), np.float32)
                    if layout == "e2e":
                        predictions[0, 0, :6] = [6, 2, 42, 30, .92, 0]
                        predictions[0, 1, :6] = [1, 3, 5, 7, .70, 0]
                    else:
                        metadata = {"description": "YOLOv5", "names": "{0: 'text'}"}
                        predictions[0, 0, :6] = [24, 16, 36, 28, .95, .97]
                        predictions[0, 1, :6] = [3, 5, 4, 4, .70, .99]
                    if segment:
                        predictions[0, 0, 6] = 1
                outputs = {"output0": predictions}
                if segment:
                    proto = np.full((1, 1, 32, 48), -10, np.float32)
                    # Two disjoint parts of the same slanted instance.
                    for points in ([[11, 9], [20, 13], [18, 17], [9, 13]],
                                   [[24, 15], [34, 20], [32, 24], [22, 19]]):
                        cv2.fillConvexPoly(proto[0, 0], np.int32(points), 10)
                    outputs["output1"] = proto
                detector = self.model(f"{layout}-{mode}", [1, 3, 32, 48], outputs, metadata)
                settings = {**config, "detector": str(detector), "detector_type": mode}

                regions = self.annotations("ocr", settings)
                self.assertEqual(len(regions), 1)
                self.assertEqual(regions[0]["data"]["transcription"], "字字")
                points = np.float32(regions[0]["data"]["points"])
                model = Ocr(settings)
                model.recognize = Mock(return_value=("字字", .99))
                self.assertEqual(model.predict(image)[0]["data"]["points"], points.tolist())
                crop = model.recognize.call_args.args[0]
                self.assertTrue(np.all(crop[:, :, 2] == 255))
                if segment:
                    self.assertTrue(np.allclose(points[:, 0].min(), 9, atol=2))
                    self.assertTrue(np.allclose(points[:, 0].max(), 34, atol=2))
                    self.assertGreater(abs(points[1, 1] - points[0, 1]), 5)
                    self.assertLess(crop.shape[0], 10)
                    self.assertGreater(crop.shape[1], 25)
                else:
                    self.assertEqual(points.tolist(), [[6, 2], [41, 2], [41, 29], [6, 29]])
                    self.assertEqual(crop.shape, (28, 36, 3))

                self.assertEqual(self.annotations("ocr", {**settings, "detector_confidence": .95}), [])
                wrong = "yolo_detect" if segment else "yolo_segment"
                with self.assertRaisesRegex(ValueError, "Expected a YOLO"):
                    Ocr({**settings, "detector_type": wrong})

    def annotations(self, task, model):
        request = self.root / "request.json"
        request.write_text(json.dumps({"task": task, "model": model, "images": [{"id": 1, "path": str(self.image)}]}))
        events = self.call("annotation-infer", [request])
        self.assertEqual(events[0]["type"], "annotations", events)
        return events[0]["annotations"]

    def test_semantic_mask_is_aligned_to_image(self):
        logits = np.zeros((1, 2, 2, 2), np.float32)
        logits[0, 1, :, 1] = 1
        path = self.model("semantic", [1, 3, 32, 32], {"logits": logits})
        masks = self.annotations("semantic", {"model": str(path), "size": 32, "classes": ["road"], "normalization": "unit"})
        rows = np.repeat([v for v, _ in masks[0]["data"]], [n for _, n in masks[0]["data"]]).reshape(24, 32)
        self.assertTrue(np.all(rows[:, :16] == 0))
        self.assertTrue(np.all(rows[:, 16:] == 1))

    def test_recognize_crop_runs_only_the_recognizer(self):
        probs = np.eye(3, dtype=np.float32)[[1, 0, 1]][None]
        recognizer = self.model("crop-recognizer", [1, 3, 48, 320], {"probs": probs})
        dictionary = self.root / "chars.txt"
        dictionary.write_text("字\n", encoding="utf8")
        request = self.root / "crop-request.json"
        request.write_text(json.dumps({
            "task": "ocr-recognize-crop", "crop": str(self.image),
            "model": {
                "model": str(recognizer), "dictionary": str(dictionary), "size": 320, "height": 48,
                "detector_type": "yolo_segment", "detector": str(self.root / "missing-detector.onnx"),
            },
        }))
        self.assertEqual(self.call("annotation-infer", [request]), [{"type": "ocr-text", "text": "字字"}])

    def test_ocr_ctc_with_and_without_text_detection(self):
        probs = np.eye(3, dtype=np.float32)[[1, 1, 0, 1]][None]
        path = self.model("ocr", [1, 3, 48, 320], {"probs": probs})
        dictionary = self.root / "chars.txt"
        dictionary.write_text("字\n", encoding="utf8")
        config = {"model": str(path), "dictionary": str(dictionary), "size": 320, "height": 48}
        whole = self.annotations("ocr", config)
        self.assertEqual(whole[0]["data"]["transcription"], "字字")
        self.assertEqual(whole[0]["data"]["points"][2], [31, 23])
        maps = np.zeros((1, 1, 32, 32), np.float32)
        maps[0, 0, 10:19, 5:24] = .9
        detector = self.model("db", [1, 3, 32, 32], {"maps": maps})
        detected = self.annotations("ocr", {**config, "detector": str(detector)})
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0]["data"]["transcription"], "字字")
        self.assertGreater(detected[0]["data"]["points"][0][0], 0)
