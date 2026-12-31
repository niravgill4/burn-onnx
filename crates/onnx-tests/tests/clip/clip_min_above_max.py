#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: clip_min_above_max.onnx
#
# Clip with min > max, where ONNX sets every value to max. Covers constant and runtime bounds
# on a float tensor and on an int64 tensor.

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def main():
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [3]),
        helper.make_tensor_value_info("min_f", TensorProto.FLOAT, []),
        helper.make_tensor_value_info("max_f", TensorProto.FLOAT, []),
        helper.make_tensor_value_info("x_i", TensorProto.INT64, [3]),
        helper.make_tensor_value_info("min_i", TensorProto.INT64, []),
        helper.make_tensor_value_info("max_i", TensorProto.INT64, []),
    ]
    outputs = [
        helper.make_tensor_value_info("static_f", TensorProto.FLOAT, [3]),
        helper.make_tensor_value_info("static_i", TensorProto.INT64, [3]),
        helper.make_tensor_value_info("runtime_f", TensorProto.FLOAT, [3]),
        helper.make_tensor_value_info("runtime_i", TensorProto.INT64, [3]),
    ]
    initializers = [
        numpy_helper.from_array(np.array(2.0, dtype=np.float32), "const_min_f"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "const_max_f"),
        numpy_helper.from_array(np.array(2, dtype=np.int64), "const_min_i"),
        numpy_helper.from_array(np.array(1, dtype=np.int64), "const_max_i"),
    ]
    nodes = [
        helper.make_node("Clip", ["x", "const_min_f", "const_max_f"], ["static_f"]),
        helper.make_node("Clip", ["x_i", "const_min_i", "const_max_i"], ["static_i"]),
        helper.make_node("Clip", ["x", "min_f", "max_f"], ["runtime_f"]),
        helper.make_node("Clip", ["x_i", "min_i", "max_i"], ["runtime_i"]),
    ]
    graph = helper.make_graph(nodes, "clip_min_above_max_graph", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, Path(__file__).resolve().parent / "clip_min_above_max.onnx")

    feeds = {
        "x": np.array([-2.0, 1.5, 6.0], dtype=np.float32),
        "min_f": np.array(4.0, dtype=np.float32),
        "max_f": np.array(3.0, dtype=np.float32),
        "x_i": np.array([-2, 1, 6], dtype=np.int64),
        "min_i": np.array(4, dtype=np.int64),
        "max_i": np.array(3, dtype=np.int64),
    }
    for output, value in zip(outputs, ReferenceEvaluator(model).run(None, feeds)):
        print(output.name, value.tolist())


if __name__ == "__main__":
    main()
