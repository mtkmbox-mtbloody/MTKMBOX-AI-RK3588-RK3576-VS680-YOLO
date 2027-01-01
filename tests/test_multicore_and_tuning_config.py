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

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import dev_server  # noqa: E402


class MultiCoreAndTuningConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.default_cfg = json.loads((REPO_ROOT / "deploy" / "config" / "default.json").read_text(encoding="utf-8"))

    def test_rk3588_defaults_and_validator_bounds(self) -> None:
        self.assertEqual(self.default_cfg["vision"]["inference_mode"], "multi_core")
        self.assertEqual(self.default_cfg["vision"]["worker_threads"], 3)
        self.assertEqual(self.default_cfg["vision"]["target_fps_limit"], 0)
        self.assertEqual(self.default_cfg["vision"]["npu_core_mask"], "core0")  # single-worker preference
        self.assertEqual(self.default_cfg["vision"]["out_of_order_policy"], "drop_stale")
        self.assertTrue(self.default_cfg["tracker"]["enabled"])
        self.assertIsNone(dev_server.validate_config(self.default_cfg))

        # 合法 3 核并发与自定义跟踪参数应通过
        good = copy.deepcopy(self.default_cfg)
        good["vision"]["inference_mode"] = "multi_core"
        good["vision"]["worker_threads"] = 3
        good["vision"]["out_of_order_policy"] = "reorder_strict"
        good["tracker"]["appearance_weight"] = 0.55
        good["tracker"]["max_coast_frames"] = 25
        self.assertIsNone(dev_server.validate_config(good))

        # 非法线程数 (>3) 必须拒绝
        bad_threads = copy.deepcopy(good)
        bad_threads["vision"]["worker_threads"] = 5
        self.assertIsNotNone(dev_server.validate_config(bad_threads))

        # low_conf >= high_conf 必须拒绝
        bad_trk = copy.deepcopy(good)
        bad_trk["tracker"]["low_conf_threshold"] = 0.55
        bad_trk["tracker"]["high_conf_threshold"] = 0.50
        self.assertIsNotNone(dev_server.validate_config(bad_trk))

        # 非法防乱序策略必须拒绝
        bad_ooo = copy.deepcopy(good)
        bad_ooo["vision"]["out_of_order_policy"] = "random"
        self.assertIsNotNone(dev_server.validate_config(bad_ooo))

    def test_packager_uses_reviewed_factory_profile(self) -> None:
        from deploy.scripts.package_customer import DEFAULT_SHA
        factory = REPO_ROOT / "deploy/config/default.json"
        self.assertEqual(hashlib.sha256(factory.read_bytes()).hexdigest(), DEFAULT_SHA)

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires bash")
    def test_first_install_respects_board_and_keeps_existing_settings(self) -> None:
        # Run only the initial profile writer with isolated fixture paths. No service or device access.
        body = (REPO_ROOT / "deploy/scripts/install_board.sh").read_text(encoding="utf-8")
        start = body.index('if [[ ! -e "$STATE_DIR/config.json"')
        snippet = body[start:body.index("\nfi\n", start) + 4]
        for soc, count in ((b"xunlong,orangepi-5-plus\0rockchip,rk3588\0", 3),
                           (b"rockchip,rk3576\0", 1), (b"vendor,rk3588\0", 1),
                           (b"rockchip,rk35880\0", 1), (None, 1)):
            with self.subTest(soc=soc), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                if soc:
                    (root / "compat").write_bytes(soc)
                code = snippet.replace("/sys/firmware/devicetree/base/compatible", "missing")
                code = code.replace("/proc/device-tree/compatible", "compat")
                env = dict(os.environ, STATE_DIR=folder, RELEASE_DIR=str(REPO_ROOT))
                def install():
                    subprocess.run(["bash", "-euc", code], cwd=folder, env=env, check=True)
                install()
                target = root / "config.json"
                self.assertEqual(target.stat().st_mode & 0o777, 0o640)
                expected = copy.deepcopy(self.default_cfg)
                if count == 1:
                    expected["vision"].update(inference_mode="single_core", worker_threads=1)
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), expected)
                expected["vision"].update(inference_mode="multi_core", worker_threads=2,
                                          target_fps_limit=75, out_of_order_policy="reorder_strict")
                saved = json.dumps(expected, indent=4).encode()
                target.write_bytes(saved)
                install()
                self.assertEqual(target.read_bytes(), saved)

    def test_http_switch_multicore_and_tracker_toggle_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = dev_server.create_server("127.0.0.1", 0, tmp, str(REPO_ROOT / "web" / "dist"))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                def req(method: str, path: str, body=None):
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    r = Request(base + path, data=data, headers={"Content-Type": "application/json"}, method=method)
                    try:
                        with urlopen(r, timeout=5) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))
                    except HTTPError as e:
                        return e.code, json.loads(e.read().decode("utf-8"))

                _, cfg = req("GET", "/api/v1/config")
                self.assertEqual(cfg["vision"]["worker_threads"], 3)
                _, st = req("GET", "/api/v1/status")
                self.assertEqual(st["vision"]["desired_npu_core_mask"], "core0,core1,core2")
                for count in (1, 2, 3):
                    cfg["vision"].update(inference_mode="single_core" if count == 1 else "multi_core",
                                         worker_threads=count, target_fps_limit=60 if count == 1 else 0,
                                         out_of_order_policy="reorder_strict" if count == 2 else "drop_stale")
                    self.assertEqual(req("PUT", "/api/v1/config", cfg)[0], 200)
                    _, cfg = req("GET", "/api/v1/config")
                    _, st = req("GET", "/api/v1/status")
                    self.assertEqual(st["vision"]["actual_worker_threads"], count)
                    self.assertEqual(st["vision"]["desired_npu_core_mask"], ",".join(f"core{i}" for i in range(count)))
                    self.assertEqual(cfg["vision"]["target_fps_limit"], 60 if count == 1 else 0)
                    self.assertEqual(st["vision"]["out_of_order_policy"], "reorder_strict" if count == 2 else "drop_stale")
                cfg["tracker"]["enabled"] = False
                code, _ = req("PUT", "/api/v1/config", cfg)
                self.assertEqual(code, 200)

                _, st = req("GET", "/api/v1/status")
                self.assertEqual(st["vision"]["inference_mode"], "multi_core")
                self.assertEqual(st["vision"]["worker_threads"], 3)

                _, frm = req("GET", "/api/v1/detections/latest")
                self.assertTrue(all(b.get("track_id", 0) == 0 for b in frm["boxes"]))

                # 恢复 tracker.enabled=True 后重新输出有效 track_id
                cfg["tracker"]["enabled"] = True
                code2, _ = req("PUT", "/api/v1/config", cfg)
                self.assertEqual(code2, 200)
                _, frm2 = req("GET", "/api/v1/detections/latest")
                self.assertTrue(len(frm2["boxes"]) > 0 and all(b.get("track_id", 0) > 0 for b in frm2["boxes"]))
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
