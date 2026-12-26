"""Offline CLI results must match the head checks, including a negative result."""

import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_onnx, onnx_runtime_export  # noqa: E402


class TestSmokeStatus(unittest.TestCase):
    def test_cli_does_not_report_failed_graph_as_success(self):
        for fp32, int8 in ((False, True), (True, False), (False, False), (True, True)):
            result = {
                "fp32": {"head_check": {"passed": fp32}},
                "int8": {"head_check": {"passed": int8}},
            }
            log = io.StringIO()
            with (
                self.subTest(fp32=fp32, int8=int8),
                TemporaryDirectory() as tmp,
                patch("importlib.util.find_spec", return_value=object()),
                patch.object(onnx_runtime_export, "run_tiny_smoke_export", return_value=result),
                redirect_stdout(log),
                redirect_stderr(log),
            ):
                rc = export_onnx.main(["--smoke", "--out-dir", tmp])
                self.assertEqual(
                    (rc == 0, "EXPORT_SMOKE_OK" in log.getvalue()),
                    (fp32 and int8, fp32 and int8),
                    log.getvalue(),
                )

    def test_quantize_dequantize_only_is_not_int8_matrix_multiplication(self):
        nodes = [
            ("quant", "QuantizeLinear", ["x", "scale"], ["q"]),
            ("dequant", "DequantizeLinear", ["q", "scale"], ["y"]),
            ("pre_classifier/Gemm", "Gemm", ["y", "w0"], ["pre"]),
            ("classifier/Gemm", "Gemm", ["pre", "w1"], ["logits"]),
        ]
        report = export_onnx.verify_fp32_classifier_head(
            [{"name": n, "op_type": op, "inputs": i, "outputs": o} for n, op, i, o in nodes],
            tensor_dtypes=dict.fromkeys(("y", "pre", "w0", "w1"), "FLOAT"),
            output_names=["logits"],
            require_backbone_quantized=True,
        )
        self.assertFalse(report["passed"])
