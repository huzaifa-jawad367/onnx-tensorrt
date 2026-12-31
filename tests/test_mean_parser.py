# SPDX-License-Identifier: Apache-2.0

"""Parser-only regression tests for the scale constant created by Mean.

Run against the parser under test with:
    python -m unittest discover -s tests -p test_mean_parser.py -v
"""

import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper
import tensorrt as trt


class MeanScaleTest(unittest.TestCase):
    def parse_scale(self, onnx_type, num_inputs):
        names = [f"x{i}" for i in range(num_inputs)]
        graph = helper.make_graph(
            [helper.make_node("Mean", names, ["y"])],
            "mean_scale",
            [helper.make_tensor_value_info(n, onnx_type, [2, 3]) for n in names],
            [helper.make_tensor_value_info("y", onnx_type, [2, 3])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=7
        )
        onnx.checker.check_model(model, full_check=True)
        logger = trt.Logger(trt.Logger.ERROR)
        with trt.Builder(logger) as builder, builder.create_network(0) as network:
            with trt.OnnxParser(network, logger) as parser:
                accepted = parser.parse(model.SerializeToString())
                errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                self.assertTrue(accepted, errors)
                constants = [
                    layer for layer in network if layer.type == trt.LayerType.CONSTANT
                ]
                self.assertEqual(len(constants), 1)
                constants[0].__class__ = trt.IConstantLayer
                # Copy, as the weights are owned by the parser.
                return np.array(constants[0].weights)

    def test_scale_matches_input_type(self):
        for onnx_type, dtype in (
            (TensorProto.FLOAT, np.float32),
            (TensorProto.FLOAT16, np.float16),
        ):
            for num_inputs in (1, 2, 3):
                with self.subTest(dtype=dtype.__name__, num_inputs=num_inputs):
                    scale = self.parse_scale(onnx_type, num_inputs)
                    self.assertEqual(scale.dtype, dtype)
                    self.assertEqual(scale.size, 1)
                    self.assertEqual(scale.item(), dtype(1 / num_inputs).item())


if __name__ == "__main__":
    unittest.main()
