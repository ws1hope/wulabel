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

    def model(self, name, shape, outputs):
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
