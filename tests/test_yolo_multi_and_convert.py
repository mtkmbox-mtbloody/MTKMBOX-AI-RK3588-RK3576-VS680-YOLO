# SPDX-License-Identifier: CPAL-1.0
# The contents of this file are subject to the Common Public Attribution License Version 1.0 (the
# “License”); you may not use this file except in compliance with the License. You may obtain a copy
# of the License at https://opensource.org/license/cpal-1-0. The License is based on the Mozilla
# Public License Version 1.1 but Sections 14 and 15 have been added to cover use of software over a
# computer network and provide for limited attribution for the Original Developer. In addition,
# Exhibit A has been modified to be consistent with Exhibit B.
# Software distributed under the License is distributed on an “AS IS” basis, WITHOUT WARRANTY OF ANY
# KIND, either express or implied. See the License for the specific language governing rights and
# limitations under the License.
# The Original Code is the original software of the MTKMBOX AIyolo edge computing system.
# The Initial Developer and Original Developer is MT血手哥 (MTKMBOX).
# Portions created by the Initial Developer are Copyright (c) MT血手哥. All Rights Reserved.

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "m0"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "board"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from rknn_model_check import (  # noqa: E402
    VALID_ARCHS,
    compute_letterbox,
    compute_roi_px,
    decode_yolo26_direct_3branch_i8,
    decode_yolo26_end2end_xyxy,
    decode_yolov5_anchor_3branch,
    decode_yolov5_flat,
    validate_manifest,
)
import convert_model  # noqa: E402
import dev_server  # noqa: E402


class MultiYoloDecoderAndManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.roi = compute_roi_px(1920, 1080, "full", 0, 0, 1, 1)
        self.lb = compute_letterbox(self.roi.width, self.roi.height, 640, 640)
        self.classes = ["person", "target"]

    def test_all_10_yolo_archs_and_sample_yolo26_manifest(self) -> None:
        sample_y26 = json.loads((REPO_ROOT / "tools" / "samples" / "sample_manifest_yolo26n.json").read_text(encoding="utf-8"))
        ok, errs = validate_manifest(sample_y26)
        self.assertTrue(ok, f"sample YOLO26 manifest errors: {errs}")

        layout_map = {
            "yolov5": ("yolov5_anchor_3branch", "yolov5_v1"),
            "yolov6": ("yolo26_direct_3branch", "yolo26_direct_v1"),
            "yolov7": ("yolov5_xywh_obj_cls_flat", "yolov5_v1"),
            "yolov8": ("yolov8_dfl_3branch", "yolov8_dfl_v1"),
            "yolov9": ("yolov8_dfl_3branch", "yolov8_dfl_v1"),
            "yolov10": ("yolo26_end2end_xyxy", "yolo26_end2end_v1"),
            "yolo11": ("yolov8_dfl_3branch", "yolov8_dfl_v1"),
            "yolo12": ("yolov8_xywh_cls_flat", "yolov8_v1"),
            "yolo26": ("yolo26_direct_3branch_score_sum", "yolo26_direct_v1"),
            "yolox": ("yolov5_xywh_obj_cls_flat", "yolov5_v1"),
        }
        self.assertEqual(set(layout_map.keys()), VALID_ARCHS)
        for arch, (layout, decoder) in layout_map.items():
            m = dict(sample_y26)
            m["id"] = f"test-{arch}"
            m["arch"] = arch
            m["output_layout"] = layout
            m["decoder_version"] = decoder
            if layout == "yolov5_anchor_3branch":
                m["anchors"] = [[10, 13, 16, 30, 33, 23], [30, 61, 62, 45, 59, 119], [116, 90, 156, 198, 373, 326]]
            ok, errs = validate_manifest(m)
            self.assertTrue(ok, f"{arch} manifest failed: {errs}")

        # 非法 anchors 必须被拒绝
        bad = dict(sample_y26)
        bad["arch"] = "yolov5"
        bad["output_layout"] = "yolov5_anchor_3branch"
        bad["decoder_version"] = "yolov5_v1"
        bad["anchors"] = [[10, 13]]
        ok, errs = validate_manifest(bad)
        self.assertFalse(ok)
        self.assertTrue(any("anchors" in e for e in errs))

    def test_yolo26_direct_3branch_i8_and_end2end(self) -> None:
        # idx=3 (gx=1, gy=1, stride=160 -> 中心 (240, 240) 在 16:9 有效图像内)
        box_i8 = [0] * (4 * 4)
        for side in range(4):
            box_i8[side * 4 + 3] = 4  # 4 * 0.25 = 1.0 cell
        cls_i8 = [-128] * (2 * 4)
        cls_i8[3] = -10  # (-10 - (-128)) / 127 ≈ 0.929
        sum_i8 = [-128, -128, -128, -10]
        boxes, skipped = decode_yolo26_direct_3branch_i8(
            box_i8, 0, 0.25,
            cls_i8, -128, 1.0 / 127.0,
            2, 2, 160,
            self.classes, 0.25, 0.45,
            self.roi, self.lb, 1920, 1080,
            score_sum_nchw=sum_i8, sum_zp=-128, sum_scale=1.0 / 127.0,
        )
        self.assertEqual(skipped, 3)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].class_id, 0)
        self.assertGreater(boxes[0].score, 0.9)

        e2e_rows = [
            [200.0, 220.0, 360.0, 420.0, 0.88, 1.0],
            [180.0, 200.0, 260.0, 300.0, 0.15, 0.0],
        ]
        e2e = decode_yolo26_end2end_xyxy(e2e_rows, self.classes, 0.25, self.roi, self.lb, 1920, 1080)
        self.assertEqual(len(e2e), 1)
        self.assertEqual(e2e[0].class_id, 1)

    def test_160_stride_32_decodes_to_original_roi(self) -> None:
        roi = compute_roi_px(1920, 1080, "center_px", 0, 0, 1, 1, 320, 320)
        lb = compute_letterbox(roi.width, roi.height, 160, 160)
        scores = [-128] * 25
        scores[12] = -10
        boxes, skipped = decode_yolo26_direct_3branch_i8(
            [4] * (4 * 25), 0, 0.25, scores, -128, 1.0 / 127,
            5, 5, 32, ["person"], 0.25, 0.45, roi, lb, 1920, 1080,
        )
        self.assertEqual((len(boxes), skipped), (1, 24))
        box = boxes[0]
        self.assertEqual((box.x1, box.y1, box.x2, box.y2), (896, 476, 1024, 604))

    def test_yolov5_flat_and_anchor_3branch(self) -> None:
        rows = [
            [320.0, 320.0, 80.0, 80.0, 0.90, 0.85, 0.10],  # obj*cls = 0.765
            [260.0, 300.0, 50.0, 50.0, 0.60, 0.10, 0.20],  # obj*cls = 0.12 < 0.25
        ]
        flat_boxes = decode_yolov5_flat(rows, self.classes, 0.25, 0.45, self.roi, self.lb, 1920, 1080)
        self.assertEqual(len(flat_boxes), 1)
        self.assertEqual(flat_boxes[0].class_id, 0)
        self.assertAlmostEqual(flat_boxes[0].score, 0.765, places=3)

        # 3-branch anchor decode (1 anchor, 2x2 grid, idx=3 -> (240, 240))
        tensor = [0.0] * (7 * 4)
        tensor[0 * 4 + 3] = 0.5
        tensor[1 * 4 + 3] = 0.5
        tensor[2 * 4 + 3] = 0.5
        tensor[3 * 4 + 3] = 0.5
        tensor[4 * 4 + 3] = 0.90  # obj
        tensor[5 * 4 + 3] = 0.10  # cls0
        tensor[6 * 4 + 3] = 0.80  # cls1 -> 0.72
        anc_boxes = decode_yolov5_anchor_3branch(
            [{"tensor_nchw": tensor, "grid_h": 2, "grid_w": 2, "stride": 160, "anchors": [80.0, 80.0], "apply_sigmoid": False}],
            self.classes, 0.25, 0.45, self.roi, self.lb, 1920, 1080,
        )
        self.assertEqual(len(anc_boxes), 1)
        self.assertEqual(anc_boxes[0].class_id, 1)
        self.assertAlmostEqual(anc_boxes[0].score, 0.72, places=3)


class BoardConvertScriptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.script = REPO_ROOT / "scripts" / "board" / "convert_model.py"

    def _run_convert(self, args: list[str], env: dict[str, str] | None = None) -> tuple[int, list[dict]]:
        proc = subprocess.run(
            [sys.executable, str(self.script), *args],
            capture_output=True,
            env=env,
            check=False,
        )
        # F09: 严格按 UTF-8 解码子进程原始字节流，保留最初的 UnicodeDecodeError（不产生 None.splitlines 二次错误）
        stdout_text = proc.stdout.decode("utf-8")
        events = []
        for line in stdout_text.splitlines():
            line = line.strip()
            if line:
                events.append(json.loads(line))
        return proc.returncode, events

    def test_f09_convert_cli_utf8_in_default_env_and_pythonutf8(self) -> None:
        """F09: 无论默认中文 Windows (GBK/无 PYTHONUTF8) 还是 PYTHONUTF8=1，命令行 JSON 输出均为合法 UTF-8。"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_onnx = tmp_path / "f09_utf8.onnx"
            fake_onnx.write_bytes(b"FAKE_ONNX_F09_UTF8_CHECK")
            out_dir = tmp_path / "models"

            base_env = dict(os.environ)
            for k in ("PYTHONUTF8", "PYTHONIOENCODING"):
                base_env.pop(k, None)

            utf8_env = dict(base_env)
            utf8_env["PYTHONUTF8"] = "1"
            utf8_env["PYTHONIOENCODING"] = "utf-8"

            for tag, env in (("default_locale_no_pythonutf8", base_env), ("pythonutf8_1", utf8_env)):
                rc, evs = self._run_convert(
                    [
                        "--input", str(fake_onnx),
                        "--output-dir", str(out_dir / tag),
                        "--id", "y26n-f09",
                        "--arch", "yolo26",
                        "--precision", "fp16",
                        "--size", "320",
                        "--dry-run-sim",
                    ],
                    env=env,
                )
                self.assertEqual(rc, 0, f"{tag}: {evs}")
                self.assertTrue(any("参数校验通过" in str(e.get("message", "")) for e in evs), f"{tag}: {evs}")
                self.assertTrue(any("已就绪" in str(e.get("message", "")) for e in evs), f"{tag}: {evs}")

    def test_160_metadata_and_fixed_onnx_size(self) -> None:
        def tensor(*shape):
            dims = [SimpleNamespace(HasField=lambda _: True, dim_value=d) for d in shape]
            value = SimpleNamespace(shape=SimpleNamespace(dim=dims))
            return SimpleNamespace(type=SimpleNamespace(HasField=lambda _: True, tensor_type=value))

        graph = SimpleNamespace(input=[tensor(1, 3, 160, 160)], output=[tensor(1, 84, 525)])
        onnx = SimpleNamespace(load=lambda _, **kwargs: SimpleNamespace(graph=graph, metadata_props=[]))
        pt = SimpleNamespace(YOLO=lambda _: SimpleNamespace(names=["item"], overrides={"imgsz": [160, 160]}))
        with patch.dict(sys.modules, {"onnx": onnx, "ultralytics": pt}):
            self.assertEqual(convert_model.inspect_model_file(Path("demo.pt"))["input_size"], 160)
            info = convert_model.inspect_model_file(Path("demo.onnx"))
            self.assertEqual((info["input_size"], info["num_classes"], info["output_layout"]),
                             (160, 80, "yolov8_xywh_cls_flat"))
            with self.assertRaisesRegex(ValueError, "160×160.*320×320"):
                convert_model.inspect_onnx_metadata(Path("demo.onnx"), "yolov8", expected_size=320)
            graph.input = [tensor(1, 3, 320, 320)]
            with self.assertRaisesRegex(ValueError, "320×320.*160×160"):
                convert_model.inspect_onnx_metadata(Path("demo.onnx"), "yolov8", expected_size=160, input_only=True)

    def test_160_simulated_package_and_size_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "demo.onnx"
            source.write_bytes(b"SIMULATION_INPUT")
            for size in (128, 160, 176, 192, 1280, 1312):
                with self.subTest(size=size):
                    rc, events = self._run_convert([
                        "--input", str(source), "--output-dir", tmp, "--id", f"demo-{size}",
                        "--arch", "yolov8", "--size", str(size), "--dry-run-sim",
                    ])
                    if size in (128, 176, 1312):
                        self.assertEqual(rc, 2, events)
                        self.assertIn("160..1280", events[-1]["message"])
                        continue
                    self.assertEqual(rc, 0, events)
                    self.assertTrue(events[-1]["simulated"])
                    manifest = json.loads(Path(events[-1]["manifest_path"]).read_text(encoding="utf-8"))
                    self.assertEqual((manifest["input"]["width"], manifest["input"]["height"]), (size, size))
                    self.assertEqual(manifest["manifest_sha256"], convert_model.canonical_manifest_sha256(manifest))
                    schema = json.loads((REPO_ROOT / "schemas" / "model_manifest.schema.json").read_text(encoding="utf-8"))
                    self.assertFalse(manifest.keys() - schema["properties"].keys())
                    ok, errors = validate_manifest(manifest, events[-1]["rknn_path"])
                    self.assertTrue(ok, errors)

    def test_convert_onnx_dry_run_and_int8_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_onnx = tmp_path / "yolo26n.onnx"
            fake_onnx.write_bytes(b"FAKE_ONNX_PAYLOAD_FOR_PIPELINE_TEST")
            out_dir = tmp_path / "models"

            # FP16 dry-run-sim 应成功并生成合法清单
            rc, evs = self._run_convert([
                "--input", str(fake_onnx),
                "--output-dir", str(out_dir),
                "--id", "y26n-fp16",
                "--arch", "yolo26",
                "--precision", "fp16",
                "--size", "416",
                "--dry-run-sim",
            ])
            self.assertEqual(rc, 0, evs)
            self.assertTrue(evs[-1]["simulated"])
            manifest_path = out_dir / "y26n-fp16" / "manifest.json"
            rknn_path = out_dir / "y26n-fp16" / "y26n-fp16.rknn"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(rknn_path.is_file())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ok, errs = validate_manifest(manifest, str(rknn_path))
            self.assertTrue(ok, errs)
            self.assertEqual(manifest["output_layout"], "yolo26_direct_3branch")
            self.assertEqual(manifest["decoder_version"], "yolo26_direct_v1")

            # INT8 缺少校准目录/标签时必须报错 (rc=4)
            rc_int8, evs_int8 = self._run_convert([
                "--input", str(fake_onnx),
                "--output-dir", str(out_dir),
                "--id", "y26n-int8-nocalib",
                "--arch", "yolo26",
                "--precision", "int8",
                "--size", "640",
                "--dry-run-sim",
            ])
            self.assertEqual(rc_int8, 4)
            self.assertIn("校准", evs_int8[-1]["message"])

            # 直接导入 .rknn 应计算真实 SHA256 且 simulated=False
            fake_rknn = tmp_path / "custom_v5.rknn"
            rknn_bytes = b"RKNN_DIRECT_IMPORT_BYTES_12345"
            fake_rknn.write_bytes(rknn_bytes)
            rc_rknn, evs_rknn = self._run_convert([
                "--input", str(fake_rknn),
                "--output-dir", str(out_dir),
                "--id", "v5-direct",
                "--arch", "yolov5",
                "--precision", "fp16",
                "--size", "640",
            ])
            self.assertEqual(rc_rknn, 0, evs_rknn)
            self.assertFalse(evs_rknn[-1]["simulated"])
            self.assertEqual(evs_rknn[-1]["sha256"], hashlib.sha256(rknn_bytes).hexdigest())
            v5_manifest = json.loads((out_dir / "v5-direct" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(v5_manifest["output_layout"], "yolov5_anchor_3branch")
            self.assertEqual(len(v5_manifest["anchors"]), 3)


class DevServerModelConvertApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.srv = dev_server.create_server("127.0.0.1", 0, self.tmp.name, str(REPO_ROOT / "web" / "dist"), require_auth=True)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"
        self._json_req("POST", "/api/v1/auth/setup", {"password": "testpassword123"})
        login = self._json_req("POST", "/api/v1/auth/login", {"password": "testpassword123"})
        self.token = login["token"]

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def _json_req(self, method: str, path: str, body: dict | None = None, auth: bool = True) -> dict:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"}
        if auth and hasattr(self, "token"):
            headers["Authorization"] = f"Bearer {self.token}"
        req = Request(self.base + path, data=data, headers=headers, method=method)
        with urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_convert_upload_and_jobs_flow(self) -> None:
        # 初始模型库应包含 YOLOv8n 与 YOLO26n 示例
        init_models = self._json_req("GET", "/api/v1/models")
        ids = {m["id"] for m in init_models["models"]}
        self.assertIn("yolov8n-coco80-640-int8-sample", ids)
        self.assertIn("yolo26n-coco80-416-int8-sample", ids)

        # 上传非允许扩展名应返回 400
        bad_qs = urlencode({"filename": "bad.txt", "arch": "yolo11", "precision": "fp16", "size": "640"})
        bad_req = Request(
            f"{self.base}/api/v1/models/convert-upload?{bad_qs}",
            data=b"hello",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(bad_req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)
        ctx.exception.close()

        # 上传 yolo11 .onnx 并轮询直到任务完成、模型注册且可切换
        qs = urlencode({
            "filename": "customer_yolo11n.onnx",
            "id": "cust-yolo11n-fp16",
            "arch": "yolo11",
            "precision": "fp16",
            "size": "160",
            "color_order": "RGB",
            "classes": "person,helmet",
        })
        up_req = Request(
            f"{self.base}/api/v1/models/convert-upload?{qs}",
            data=b"FAKE_YOLO11_ONNX_BYTES",
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urlopen(up_req, timeout=5) as resp:
            self.assertEqual(resp.status, 202)
            accepted = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(accepted["job"]["model_id"], "cust-yolo11n-fp16")

        deadline = time.monotonic() + 10.0
        final_job = None
        while time.monotonic() < deadline:
            jobs_resp = self._json_req("GET", "/api/v1/models/jobs")
            final_job = jobs_resp["jobs"][0]
            if final_job["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.1)
        self.assertIsNotNone(final_job)
        self.assertEqual(final_job["status"], "succeeded", final_job)
        self.assertTrue(final_job["simulated"])

        models_after = self._json_req("GET", "/api/v1/models")
        added = next((m for m in models_after["models"] if m["id"] == "cust-yolo11n-fp16"), None)
        self.assertIsNotNone(added)
        self.assertEqual(added["arch"], "yolo11")
        self.assertEqual((added["input"]["width"], added["input"]["height"]), (160, 160))
        self.assertEqual(added["classes"], ["person", "helmet"])

        sw = self._json_req("POST", "/api/v1/models/switch", {"model_id": "cust-yolo11n-fp16"})
        self.assertEqual(sw["active_model_id"], "cust-yolo11n-fp16")

        # 直接上传 .rknn (yolox) 应标记 simulated=False 并计算真实 SHA256
        rknn_raw = b"RKNN_DIRECT_YOLOX_BYTES_987654321"
        qs_rknn = urlencode({
            "filename": "yolox_s.rknn",
            "id": "cust-yolox-direct",
            "arch": "yolox",
            "precision": "fp16",
            "size": "640",
            "color_order": "BGR",
            "classes": "person,car",
        })
        up_rknn = Request(
            f"{self.base}/api/v1/models/convert-upload?{qs_rknn}",
            data=rknn_raw,
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        with urlopen(up_rknn, timeout=5) as resp:
            self.assertEqual(resp.status, 202)
        deadline2 = time.monotonic() + 10.0
        final_rknn_job = None
        while time.monotonic() < deadline2:
            jr2 = self._json_req("GET", "/api/v1/models/jobs")
            final_rknn_job = jr2["jobs"][0]
            if final_rknn_job["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.1)
        self.assertIsNotNone(final_rknn_job)
        self.assertEqual(final_rknn_job["status"], "succeeded", final_rknn_job)
        self.assertFalse(final_rknn_job["simulated"])
        models_final = self._json_req("GET", "/api/v1/models")
        yolox_m = next((m for m in models_final["models"] if m["id"] == "cust-yolox-direct"), None)
        self.assertIsNotNone(yolox_m)
        self.assertEqual(yolox_m["sha256"], hashlib.sha256(rknn_raw).hexdigest())
        self.assertEqual(yolox_m["output_layout"], "yolov5_xywh_obj_cls_flat")
        self.assertEqual(yolox_m["decoder_version"], "yolov5_v1")


if __name__ == "__main__":
    unittest.main()
