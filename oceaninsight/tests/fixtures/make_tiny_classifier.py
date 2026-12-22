"""Writes ``tiny_classifier.onnx``: a three-class network small enough to keep in the repository.

It is NOT a trained model.  It averages the image and maps the average to three
classes ("mostly background", "in between", "mostly dark"), which makes its
answers predictable in tests of the classifier path.  Needs the ``onnx`` package:

    python tests/fixtures/make_tiny_classifier.py
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

SIZE = 32
w = np.zeros((3, 3), np.float32)
w[0, 0], w[2, 0] = 4.0, -4.0            # class 0 likes a bright average, class 2 a dark one
b = np.array([0.0, 2.0, 0.0], np.float32)

graph = helper.make_graph(
    [helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
     helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
     helper.make_node("Gemm", ["flat", "W", "B"], ["logits"], transB=1)],
    "tiny_classifier",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, SIZE, SIZE])],
    [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3])],
    [helper.make_tensor("W", TensorProto.FLOAT, w.shape, w.flatten().tolist()),
     helper.make_tensor("B", TensorProto.FLOAT, b.shape, b.tolist())],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="oceaninsight-tests")
model.ir_version = 7
onnx.checker.check_model(model)
out = Path(__file__).with_name("tiny_classifier.onnx")
onnx.save(model, str(out))
print("written", out, out.stat().st_size, "bytes")
