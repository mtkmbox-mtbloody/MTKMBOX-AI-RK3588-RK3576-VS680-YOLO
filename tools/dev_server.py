#!/usr/bin/env python3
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

"""Mt血手算力盒子系统 开发机离线模拟管理服务（仅用于无实板时验证前端界面、API 契约与自动化测试）。

声明：
- 所有视频帧、帧率、延迟、温度和检测框均为本地合成模拟数据，所有响应均带 `simulated: true`。
- 绝不包含自动控制鼠标、宏或网络鼠标注入接口。
- 盒子正式运行时使用 Go `services/control-api` + C++20 `vision`/`mouse-bridge`，不依赖本脚本。
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import hashlib
import hmac
import io
import json
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "m0"))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "board"))

from rknn_model_check import (  # noqa: E402
    MODEL_DIMENSION_RULE, VALID_ARCHS, compute_letterbox, compute_roi_px,
    is_valid_model_dimension, is_valid_model_id, validate_manifest,
)
from debug_capture import (  # noqa: E402
    DebugCaptureSession,
    MAX_KEYFRAME_PAIRS,
    list_saved_sessions as list_debug_sessions,
    validate_session_and_frame_path,
    validate_session_zip_path,
)
from edid_cloner import (  # noqa: E402
    _commit_binding_state,
    _save_immutable_revision,
    _write_bytes_atomic,
    _write_json_atomic,
    build_exact_cloned_edid,
    build_safe_cloned_edid,
    build_status_snapshot,
    build_synthetic_sample_monitor_edid,
    classify_edid_store,
    load_runtime_flags,
    parse_edid,
    save_runtime_flags,
    validate_factory_backup,
)
from feedback_sanitizer import (  # noqa: E402
    build_ai_safe_export_bundle,
    build_isolated_feedback_report,
    format_copyable_ticket,
    sanitize_diagnostics,
    sanitize_recent_logs,
)
from mtkmbox_serial_probe import (  # noqa: E402
    EdgeTriggerEngine,
    MouseButtonState,
    TriggerRule,
    discover_ch343_ports,
)
from tracker_ref import DynamicTracker, TrackObs  # noqa: E402

try:
    from PIL import Image, ImageDraw
    HAS_PILLOW = True
except ImportError:
    HAS_PILLOW = False


RE_REDACT = re.compile(r"(?i)(wifi_password|passphrase|password|secret|token|authorization|cookie|serial|psk)\s*[:=]\s*[^\s,;]+")
RE_CAL_LABEL = re.compile(r"^[a-zA-Z0-9._-]{1,48}$")


def redact_text(msg: str) -> str:
    return RE_REDACT.sub(r"\1=[REDACTED]", msg)


def hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 12000).hex()


def normalize_loopout(cfg: dict[str, Any]) -> Optional[str]:
    vision = cfg.setdefault("vision", {})
    if not isinstance(vision, dict) or not isinstance(vision.setdefault("hdmi_loopout", False), bool):
        return "vision.hdmi_loopout 必须为布尔值"
    return None


def validate_config(cfg: dict[str, Any]) -> Optional[str]:
    if error := normalize_loopout(cfg):
        return error
    if cfg.get("schema_version") != "1.0":
        return "schema_version 必须为 1.0"
    det = cfg.get("detection", {})
    conf = float(det.get("confidence_threshold", -1))
    iou = float(det.get("nms_iou_threshold", -1))
    max_det = int(det.get("max_detections", 100))
    if not (0.05 <= conf <= 0.99):
        return "confidence_threshold 必须在 [0.05, 0.99]"
    if not (0.05 <= iou <= 0.95):
        return "nms_iou_threshold 必须在 [0.05, 0.95]"
    if not (1 <= max_det <= 300):
        return "max_detections 必须在 [1, 300]"
    vis = cfg.get("vision", {})
    buf_cnt = int(vis.get("buffer_count", 4))
    if not (2 <= buf_cnt <= 8):
        return "vision.buffer_count 必须在 [2, 8]"
    inf_mode = str(vis.get("inference_mode", "single_core") or "single_core")
    if inf_mode not in ("single_core", "multi_core"):
        return "vision.inference_mode 必须为 single_core 或 multi_core"
    workers = int(vis.get("worker_threads", 1) or 1)
    if not (1 <= workers <= 3):
        return "vision.worker_threads 必须在 [1, 3]"
    mask_map = {
        "": "",
        "core0": "core0", "CORE_0": "core0",
        "core1": "core1", "CORE_1": "core1",
        "core2": "core2", "CORE_2": "core2",
        "core0_1": "core0_1", "CORE_0_1": "core0_1", "core01": "core0_1",
        "core0_1_2": "core0_1_2", "CORE_0_1_2": "core0_1_2", "core012": "core0_1_2",
        "auto": "auto", "AUTO": "auto",
    }
    raw_mask = str(vis.get("npu_core_mask", "") or "")
    if raw_mask not in mask_map:
        return "vision.npu_core_mask invalid"
    if raw_mask:
        vis["npu_core_mask"] = mask_map[raw_mask]
    ooo = str(vis.get("out_of_order_policy", "drop_stale") or "drop_stale")
    if ooo not in ("drop_stale", "reorder_strict"):
        return "vision.out_of_order_policy 必须为 drop_stale 或 reorder_strict"
    fps_lim = int(vis.get("target_fps_limit", 0) or 0)
    if not (0 <= fps_lim <= 240):
        return "vision.target_fps_limit 必须在 [0, 240]"
    trk = cfg.get("tracker")
    if isinstance(trk, dict):
        hc = float(trk.get("high_conf_threshold", 0.50))
        lc = float(trk.get("low_conf_threshold", 0.12))
        aw = float(trk.get("appearance_weight", 0.42))
        mc = int(trk.get("max_coast_frames", 18))
        cd = float(trk.get("coast_velocity_decay", 0.95))
        ri = float(trk.get("reacquire_iou_min", 0.15))
        if not (0.10 <= hc <= 0.95) or not (0.05 <= lc <= 0.60) or lc >= hc:
            return "tracker 高/低置信度阈值越界或 low >= high"
        if not (0.0 <= aw <= 0.85):
            return "tracker.appearance_weight 必须在 [0.0, 0.85]"
        if not (1 <= mc <= 60):
            return "tracker.max_coast_frames 必须在 [1, 60]"
        if not (0.80 <= cd <= 1.0):
            return "tracker.coast_velocity_decay 必须在 [0.80, 1.0]"
        if not (0.05 <= ri <= 0.80):
            return "tracker.reacquire_iou_min 必须在 [0.05, 0.80]"
    roi = det.get("roi", {})
    roi_mode = roi.get("mode")
    if roi_mode not in ("full", "rect", "center_px"):
        return "roi.mode 必须为 full、rect 或 center_px"
    if roi_mode == "center_px":
        pw = int(roi.get("pixel_width", 320) or 0)
        ph = int(roi.get("pixel_height", 320) or 0)
        if not (32 <= pw <= 3840) or not (32 <= ph <= 2160):
            return "roi.pixel_width/pixel_height 越界（[32,3840] x [32,2160]）"
    else:
        rx, ry = float(roi.get("x", -1)), float(roi.get("y", -1))
        rw, rh = float(roi.get("width", -1)), float(roi.get("height", -1))
        if rx < 0 or ry < 0 or rw <= 0 or rh <= 0 or rx + rw > 1.0001 or ry + rh > 1.0001:
            return "ROI 归一化坐标越界"
    prev = cfg.get("preview", {})
    fps = int(prev.get("max_fps", 0))
    if not (1 <= fps <= 120):
        return "preview.max_fps 必须在 [1, 120]"
    sys_cfg = cfg.get("system", {})
    if sys_cfg.get("record_video") is True or sys_cfg.get("upload_cloud") is True:
        return "首版禁止开启录像或云端上传"
    supported_actions = {"toggle_detection", "start_detection", "stop_detection", "log_event"}
    legacy_disabled_actions = {"toggle_preview", "switch_preset", "local_webhook"}
    mtk = cfg.get("mtkmbox", {})
    mtk_proto = str(mtk.get("protocol", "") or "")
    if mtk_proto not in ("", "auto", "makcu_ascii", "ferrum_ascii"):
        return "mtkmbox.protocol 必须为 auto、makcu_ascii 或 ferrum_ascii"
    for tr in mtk.get("triggers", []):
        act = tr.get("action")
        if act == "circle_test":
            if (tr.get("button") not in ("left", "right", "middle", "side1", "side2")
                    or tr.get("edge") != "while_held" or tr.get("target")
                    or (tr.get("enabled") and mtk_proto == "ferrum_ascii")):
                return "转圈测试仅支持 MAKCU 按住触发，不接受额外参数"
            continue
        if act in supported_actions:
            continue
        if not tr.get("enabled", False) and act in legacy_disabled_actions:
            continue
        return f"不支持或板端暂未接入执行的触发动作: {act}"
    return None


class SimState:
    def __init__(
        self,
        state_dir: str,
        default_cfg_path: str,
        static_dir: str,
        require_auth: bool = False,
        protect_writes: bool = False,
        enforce_first_boot_edid: bool = False,
    ) -> None:
        self.lock = threading.Lock()
        self.state_dir = state_dir
        self.static_dir = static_dir
        self.require_auth = require_auth
        self.protect_writes = protect_writes
        self.enforce_first_boot_edid = enforce_first_boot_edid
        os.makedirs(state_dir, exist_ok=True)
        self.cfg_path = os.path.join(state_dir, "config.json")
        self.cfg_bak_path = self.cfg_path + ".prev"
        self.net_snap_path = os.path.join(state_dir, "confirmed_network.json")
        if not os.path.exists(self.cfg_path):
            with open(default_cfg_path, "r", encoding="utf-8") as f:
                self.cfg = json.load(f)
            self._write_atomic(self.cfg_path, self.cfg)
        else:
            with open(self.cfg_path, "r", encoding="utf-8") as f:
                self.cfg = json.load(f)
        if error := normalize_loopout(self.cfg):
            raise ValueError(error)
        if os.path.isfile(self.net_snap_path):
            with open(self.net_snap_path, "r", encoding="utf-8") as f:
                self.confirmed_network = json.load(f)
        else:
            self.confirmed_network = json.loads(json.dumps(self.cfg.get("network", {})))
            self._write_atomic(self.net_snap_path, self.confirmed_network)

        self.cred_salt: Optional[bytes] = None
        self.cred_hash: Optional[str] = None
        self.sessions: dict[str, float] = {}
        self.start_time = time.monotonic()
        self.frame_seq = 0
        self.signal_gen = 1
        self.hdmi_locked = True
        self.vision_running = True
        self.mouse_running = True
        self.mtkmbox_running = True
        self.mtkmbox_buttons = MouseButtonState()
        self.button_presses = dict.fromkeys(("left", "right", "middle", "side1", "side2"), 0)
        self.mtkmbox_last_trigger = "无"
        self.mtkmbox_engine = EdgeTriggerEngine([], debounce_ms=15.0)
        self._sync_mtkmbox_rules_locked()
        self.tracker = DynamicTracker()
        self.last_track_ts = time.monotonic()
        self.sim_scenario = "crossing"  # crossing | normal
        self.preview_viewers = 0
        self.logs: List[dict[str, str]] = []
        self.net_pending = False
        self.net_boot_id = secrets.token_hex(8)
        self.net_tx_seq = 0
        self.net_tx_id = ""
        self.net_applied_snapshot: Optional[dict[str, Any]] = None
        self.net_expires_at = 0.0
        self.net_last_msg = ""
        self.net_timer: Optional[threading.Timer] = None
        self.last_usb_compare: Optional[dict[str, Any]] = None
        self.convert_running = False
        self.convert_jobs: List[dict[str, Any]] = []
        self.models_dir = os.path.join(state_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)

        # 省流在线增量更新沙盒状态（调用真实 scripts/board/ota_updater.py 差分引擎）
        self.ota_install_dir = os.path.join(state_dir, "ota_sim", "installed")
        self.ota_backup_dir = os.path.join(state_dir, "ota_sim", "backups")
        self.ota_repo_dir = os.path.join(state_dir, "ota_sim", "server_repo")
        self.ota_running = False
        self.ota_state: dict[str, Any] = {
            "simulated": True,
            "current_version": "1.0.0",
            "running": False,
            "status": "idle",
            "progress": 0,
            "stage": "idle",
            "message": "待手动点击检查更新（默认不后台轮询，开发机模拟将自动演示真实块级差分省流流程）",
            "last_checked_at": "",
            "etag": "",
            "plan": None,
            "snapshots": [],
            "logs": [],
        }
        self._ensure_ota_sim_fixture()
        self.cfg.setdefault(
            "ota",
            {
                "manifest_url": "https://mtkmbox-mtbloody.github.io/aiyolo-ota/stable/update-manifest.json",
                "channel": "stable",
                "auto_check": False,
                "allow_downgrade": False,
            },
        )
        self.cfg.setdefault("vision", {}).setdefault("inference_mode", "single_core")
        self.cfg["vision"].setdefault("worker_threads", 1)
        self.cfg["vision"].setdefault("npu_core_mask", "core0")
        self.cfg["vision"].setdefault("out_of_order_policy", "drop_stale")
        self.cfg["vision"].setdefault("native_int8_postprocess", True)
        self.cfg["vision"].setdefault("target_fps_limit", 0)
        self.cfg.setdefault(
            "tracker",
            {
                "enabled": True,
                "high_conf_threshold": 0.50,
                "low_conf_threshold": 0.12,
                "appearance_weight": 0.42,
                "gmc_enabled": True,
                "max_coast_frames": 18,
                "coast_velocity_decay": 0.95,
                "reacquire_iou_min": 0.15,
            },
        )
        self.cfg.setdefault("network", {}).setdefault("fallback_wired_ip", "192.168.168.50")
        self.cfg.setdefault(
            "feedback",
            {
                "endpoint_url": "",
                "include_diagnostics_default": True,
                "include_logs_default": True,
            },
        )
        self.fb_inbox_dir = os.path.join(state_dir, "feedback", "inbox")
        self.fb_quarantine_dir = os.path.join(state_dir, "feedback", "quarantine")
        os.makedirs(self.fb_inbox_dir, exist_ok=True)
        os.makedirs(self.fb_quarantine_dir, exist_ok=True)
        self.fb_submit_stamps: List[float] = []

        # 按需异常抓拍诊断会话状态（原图 + 诊断叠加图双图，最多保留最近 3 次）
        self.debug_cap_dir = Path(state_dir) / "debug_captures"
        self.debug_cap_dir.mkdir(parents=True, exist_ok=True)
        self.edid_dir = Path(state_dir) / "edid"
        self.edid_dir.mkdir(parents=True, exist_ok=True)
        self.debug_cap_recording = False
        self.debug_cap_stop_ev = threading.Event()
        self.debug_cap_meta: dict[str, Any] = {
            "mode": "",
            "elapsed_sec": 0.0,
            "duration_sec": 10.0,
            "frames_analyzed": 0,
            "keyframes_saved": 0,
        }

        # 模拟板端 Wi-Fi 配网状态（方便无实板时在浏览器体验扫描/连接/忘记）
        self.sim_wifi_ssid = ""
        self.sim_wifi_ip = ""
        self.sim_wifi_signal = 0
        self.sim_wifi_saved: List[dict[str, Any]] = []
        self.sim_wifi_scan_list: List[dict[str, Any]] = [
            {"ssid": "HomeWiFi-5G", "signal": 92, "security": "WPA2", "band": "5GHz"},
            {"ssid": "MTKMBOX-Lab", "signal": 84, "security": "WPA2 WPA3", "band": "5GHz"},
            {"ssid": "ChinaNet-2.4G", "signal": 66, "security": "WPA2", "band": "2.4GHz"},
            {"ssid": "Studio-Guest", "signal": 51, "security": "WPA2", "band": "2.4GHz"},
        ]

        self.vision_instance_id = f"vis-sim-{secrets.token_hex(4)}"
        self.confirmed_active_model: Optional[dict[str, Any]] = None

        # 示例模型库（明确标记不含真实 .rknn 权重）
        self.models: List[dict[str, Any]] = []
        for sample_file in ("sample_manifest_yolov8n.json", "sample_manifest_yolo26n.json"):
            sample_path = os.path.join(REPO_ROOT, "tools", "samples", sample_file)
            if os.path.isfile(sample_path):
                with open(sample_path, "r", encoding="utf-8") as f:
                    sm = json.load(f)
                item = {
                    **sm,
                    "valid": True,
                    "errors": [],
                    "simulated_weights": True,
                    "trial_status": "模拟示例（待实板导入真实 .rknn）",
                }
                item["manifest_sha256"] = self._canonical_manifest_sha256(item)
                self.models.append(item)
        if not self.cfg["detection"].get("active_model_id") and self.models:
            self.cfg["detection"]["active_model_id"] = self.models[0]["id"]
        init_active = next(
            (m for m in self.models if m["id"] == self.cfg["detection"].get("active_model_id")),
            self.models[0] if self.models else None,
        )
        if init_active is not None:
            self.confirmed_active_model = copy.deepcopy(init_active)
            if not self.cfg["detection"].get("active_model_sha256"):
                self.cfg["detection"]["active_model_sha256"] = str(init_active.get("sha256", "")).lower()
            if not self.cfg["detection"].get("active_model_manifest_sha256"):
                self.cfg["detection"]["active_model_manifest_sha256"] = str(init_active.get("manifest_sha256", "")).lower()
        self.add_log("info", "simulator", "离线模拟管理服务启动（所有检测与性能数据均为合成模拟）")

    @staticmethod
    def _canonical_manifest_sha256(m: dict[str, Any]) -> str:
        inp = m.get("input") or {}
        classes = [str(c) for c in (m.get("classes") or [])]
        anchors = m.get("anchors") or []
        anc_str = ";".join(
            ",".join(str(int(round(float(v) * 1000.0))) for v in grp)
            for grp in anchors
        )
        cls_str = "\x1f".join(classes)
        canon = (
            f"id={m.get('id', '')}\n"
            f"sha256={str(m.get('sha256', '')).lower()}\n"
            f"target_platform={m.get('target_platform') or 'rk3588'}\n"
            f"arch={m.get('arch') or 'yolov8'}\n"
            f"input={int(inp.get('width') or 640)}x{int(inp.get('height') or 640)}x{int(inp.get('channels') or 3)}:"
            f"{inp.get('color_order') or 'RGB'}:{inp.get('dtype') or 'uint8'}\n"
            f"output_layout={m.get('output_layout') or 'yolov8_dfl_3branch'}\n"
            f"decoder_version={m.get('decoder_version') or 'yolov8_dfl_v1'}\n"
            f"classes={cls_str}\n"
            f"anchors={anc_str}\n"
        )
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def _resolve_confirmed_active_model_locked(self) -> Optional[dict[str, Any]]:
        det = self.cfg.get("detection", {})
        act_id = str(det.get("active_model_id", "")).strip()
        act_sha = str(det.get("active_model_sha256", "")).strip().lower()
        act_msha = str(det.get("active_model_manifest_sha256", "")).strip().lower()
        if not act_id:
            return None
        if self.confirmed_active_model and self.confirmed_active_model.get("id") == act_id:
            cm_sha = str(self.confirmed_active_model.get("sha256", "")).lower()
            cm_msha = str(self.confirmed_active_model.get("manifest_sha256", "")).lower()
            if (not act_sha or cm_sha == act_sha) and (not act_msha or cm_msha == act_msha):
                return self.confirmed_active_model
        for m in self.models:
            if m.get("id") != act_id:
                continue
            m_sha = str(m.get("sha256", "")).lower()
            m_msha = str(m.get("manifest_sha256") or self._canonical_manifest_sha256(m)).lower()
            if (not act_sha or m_sha == act_sha) and (not act_msha or m_msha == act_msha):
                return m
        return None

    def _sync_mtkmbox_rules_locked(self) -> None:
        mtk = self.cfg.get("mtkmbox", {})
        rules = [
            TriggerRule(
                id=str(r["id"]),
                name=str(r["name"]),
                enabled=bool(r.get("enabled", True)),
                button=str(r["button"]),
                edge=str(r["edge"]),
                action=str(r["action"]),
                target=str(r.get("target", "")),
            )
            for r in mtk.get("triggers", [])
        ]
        self.mtkmbox_engine.update_rules(rules, float(mtk.get("debounce_ms", 15)))

    def simulate_mtkmbox_button(self, button: str, pressed: bool) -> dict[str, Any]:
        with self.lock:
            if button not in ("left", "right", "middle", "side1", "side2"):
                raise ValueError("不支持的按键名")
            if pressed and not getattr(self.mtkmbox_buttons, button):
                self.button_presses[button] += 1
            setattr(self.mtkmbox_buttons, button, pressed)
            self.mtkmbox_buttons.ts_ms = time.monotonic() * 1000.0
            fired = []
            if self.mtkmbox_running and self.cfg.get("mtkmbox", {}).get("enabled", True):
                events = self.mtkmbox_engine.process(self.mtkmbox_buttons)
                for ev in events:
                    self.mtkmbox_last_trigger = f"{ev.rule_name} ({ev.button}:{ev.edge} -> {ev.action})"
                    if ev.action == "toggle_detection":
                        self.cfg["detection"]["enabled"] = not self.cfg["detection"]["enabled"]
                    elif ev.action == "start_detection":
                        self.cfg["detection"]["enabled"] = True
                    elif ev.action == "stop_detection":
                        self.cfg["detection"]["enabled"] = False
                    elif ev.action == "toggle_preview":
                        self.cfg["preview"]["enabled"] = not self.cfg["preview"]["enabled"]
                    elif ev.action == "switch_preset" and ev.target:
                        preset = next((p for p in self.cfg["detection"]["presets"] if p["name"] == ev.target), None)
                        if preset:
                            self.cfg["detection"]["confidence_threshold"] = preset["confidence_threshold"]
                            self.cfg["detection"]["nms_iou_threshold"] = preset["nms_iou_threshold"]
                            self.cfg["detection"]["roi"] = dict(preset["roi"])
                            self.cfg["detection"]["enabled_class_ids"] = list(preset["enabled_class_ids"])
                            self.cfg["detection"]["active_preset"] = preset["name"]
                    self.add_log("info", "mtkmbox", f"触发板端动作: {self.mtkmbox_last_trigger}")
                    fired.append({"rule_name": ev.rule_name, "action": ev.action, "button": ev.button, "edge": ev.edge})
            return {
                "buttons": self.mtkmbox_buttons.as_dict(),
                "fired_events": fired,
                "last_trigger": self.mtkmbox_last_trigger,
                "detection_enabled": self.cfg["detection"]["enabled"],
                "preview_enabled": self.cfg["preview"]["enabled"],
                "active_preset": self.cfg["detection"]["active_preset"],
            }

    def _write_atomic(self, target: str, obj: dict[str, Any]) -> None:
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)

    def add_log(self, level: str, source: str, message: str) -> None:
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "level": level,
            "source": source,
            "message": redact_text(message),
        }
        self.logs.append(entry)
        if len(self.logs) > 300:
            self.logs = self.logs[-300:]

    def setup_password(self, password: str) -> Tuple[bool, str]:
        with self.lock:
            if self.cred_hash is not None:
                return False, "管理员密码已初始化"
            if len(password) < 8:
                return False, "密码长度至少 8 位"
            self.cred_salt = secrets.token_bytes(16)
            self.cred_hash = hash_password(password, self.cred_salt)
            self.add_log("info", "auth", "管理员密码已初始化")
            return True, ""

    def login(self, password: str) -> Optional[str]:
        with self.lock:
            if self.cred_hash is None or self.cred_salt is None:
                return None
            got = hash_password(password, self.cred_salt)
            if not hmac.compare_digest(got, self.cred_hash):
                self.add_log("warn", "auth", "管理员登录失败")
                return None
            tok = secrets.token_hex(24)
            self.sessions[tok] = time.monotonic() + 12 * 3600
            return tok

    def valid_token(self, tok: Optional[str]) -> bool:
        if not tok:
            return False
        with self.lock:
            exp = self.sessions.get(tok)
            if exp is None or time.monotonic() > exp:
                self.sessions.pop(tok, None)
                return False
            return True

    def change_password(self, old_pw: str, new_pw: str) -> Tuple[bool, str]:
        with self.lock:
            if self.cred_hash is None or self.cred_salt is None:
                return False, "尚未初始化"
            if len(new_pw) < 8:
                return False, "新密码长度至少 8 位"
            if not hmac.compare_digest(hash_password(old_pw, self.cred_salt), self.cred_hash):
                return False, "当前密码不正确"
            self.cred_salt = secrets.token_bytes(16)
            self.cred_hash = hash_password(new_pw, self.cred_salt)
            self.sessions.clear()
            self.add_log("info", "auth", "管理员密码已更新，全部旧会话已失效")
            return True, ""

    def network_status_locked(self) -> dict[str, Any]:
        rem = max(0, int(self.net_expires_at - time.monotonic())) if self.net_pending else 0
        return {
            "pending": self.net_pending,
            "tx_id": self.net_tx_id if self.net_pending else "",
            "remaining_sec": rem,
            "last_message": self.net_last_msg,
        }

    def begin_network_guard(self, timeout_sec: int) -> dict[str, Any]:
        timeout_sec = max(30, min(300, int(timeout_sec)))
        with self.lock:
            if self.net_timer is not None:
                self.net_timer.cancel()
            self.net_tx_seq += 1
            cur_tx = f"net-{self.net_boot_id}-{self.net_tx_seq}"
            self.net_pending = True
            self.net_tx_id = cur_tx
            self.net_applied_snapshot = json.loads(json.dumps(self.cfg.get("network", {})))
            self.net_expires_at = time.monotonic() + timeout_sec
            self.net_last_msg = f"模拟网络变更 ({cur_tx}) 已进入确认倒计时（{timeout_sec}s 未确认将自动回滚）"
            self.add_log("warn", "network", self.net_last_msg)

            def _auto_rollback() -> None:
                with self.lock:
                    if not self.net_pending or self.net_tx_id != cur_tx:
                        return
                    self.net_pending = False
                    self.net_tx_id = ""
                    self.net_applied_snapshot = None
                    self.net_last_msg = "超时未确认，已仅回滚网络配置至上次已确认基线（保留其他参数修改）"
                    self.rollback_network_only_locked()
                    self.add_log("warn", "network", self.net_last_msg)

            self.net_timer = threading.Timer(timeout_sec, _auto_rollback)
            self.net_timer.daemon = True
            self.net_timer.start()
            return self.network_status_locked()

    def rollback_network_only_locked(self) -> dict[str, Any]:
        snap = self.confirmed_network
        if os.path.isfile(self.net_snap_path):
            with open(self.net_snap_path, "r", encoding="utf-8") as f:
                snap = json.load(f)
        self.cfg["network"] = json.loads(json.dumps(snap))
        self.cfg["config_version"] = self.cfg["config_version"] + 1
        self.cfg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._write_atomic(self.cfg_path, self.cfg)
        return self.cfg

    def confirm_network_guard(self, expected_tx_id: str = "") -> Tuple[int, dict[str, Any]]:
        with self.lock:
            clean_tx = (expected_tx_id or "").strip()
            if not clean_tx:
                return 409, {"ok": False, "error": "网络确认缺少事务编号 tx_id，已拒绝（T10）"}
            if not self.net_pending:
                return 409, {"ok": False, "error": "当前没有待确认的网络变更事务，禁止写入基线"}
            if time.monotonic() >= self.net_expires_at:
                return 409, {"ok": False, "error": "该网络变更事务已超时过期，禁止确认"}
            if clean_tx != self.net_tx_id:
                return 409, {"ok": False, "error": f"网络事务 ID 不匹配（当前为 {self.net_tx_id}）"}
            snap = self.net_applied_snapshot or json.loads(json.dumps(self.cfg.get("network", {})))
            self._write_atomic(self.net_snap_path, snap)
            self.confirmed_network = json.loads(json.dumps(snap))
            if self.net_timer is not None:
                self.net_timer.cancel()
                self.net_timer = None
            self.net_pending = False
            self.net_tx_id = ""
            self.net_applied_snapshot = None
            self.net_last_msg = "新网络配置已确认生效并更新独立网络基线"
            self.add_log("info", "network", self.net_last_msg)
            return 200, self.network_status_locked()

    def current_detection_frame(self) -> dict[str, Any]:
        with self.lock:
            self.frame_seq += 1
            fid = self.frame_seq
            det_cfg = self.cfg["detection"]
            roi_cfg = det_cfg["roi"]
            src_w, src_h = 1920, 1080
            roi = compute_roi_px(
                src_w,
                src_h,
                roi_cfg["mode"],
                roi_cfg.get("x", 0.0),
                roi_cfg.get("y", 0.0),
                roi_cfg.get("width", 1.0),
                roi_cfg.get("height", 1.0),
                int(roi_cfg.get("pixel_width", 320) or 320),
                int(roi_cfg.get("pixel_height", 320) or 320),
            )
            active_model = self._resolve_confirmed_active_model_locked() or (self.models[0] if self.models else None)
            if active_model is None:
                return {
                    "frame_id": 0,
                    "signal_generation": self.signal_gen,
                    "hdmi_locked": bool(self.hdmi_locked),
                    "monotonic_ts_ns": time.monotonic_ns(),
                    "simulated": True,
                    "vision_instance_id": self.vision_instance_id,
                    "source_width": 0,
                    "source_height": 0,
                    "model_id": "",
                    "model_sha256": "",
                    "model_manifest_sha256": "",
                    "preprocess_path": "unverified",
                    "roi_px": {"x": 0, "y": 0, "width": 0, "height": 0},
                    "letterbox": {"input_width": 0, "input_height": 0, "scale": 0.0, "pad_x": 0.0, "pad_y": 0.0},
                    "boxes": [],
                    "near_miss_boxes": [],
                    "timings_ms": {
                        "capture_wait_ms": 0.0, "queue_wait_ms": 0.0, "preprocess_ms": 0.0,
                        "infer_ms": 0.0, "postprocess_ms": 0.0, "board_total_ms": 0.0,
                    },
                }
            in_w = int(active_model["input"]["width"])
            in_h = int(active_model["input"]["height"])
            lb = compute_letterbox(roi.width, roi.height, in_w, in_h)
            classes = active_model["classes"]
            allowed = set(det_cfg.get("enabled_class_ids", []))
            active_sha = str(active_model.get("sha256", "")).lower()
            active_msha = str(active_model.get("manifest_sha256") or self._canonical_manifest_sha256(active_model)).lower()

            boxes: List[dict[str, Any]] = []
            near_miss_boxes: List[dict[str, Any]] = []
            edid_st_cur = build_status_snapshot(self.edid_dir)
            edid_gated = (
                self.enforce_first_boot_edid
                and bool(self.cfg.get("system", {}).get("require_first_boot_edid", True))
                and not (bool(edid_st_cur.get("edid_provisioned", False)) and bool(edid_st_cur.get("readback_verified", False)))
            )
            if self.vision_running and det_cfg["enabled"] and self.hdmi_locked and not edid_gated:
                now_t = time.monotonic()
                dt = max(0.02, min(0.25, now_t - self.last_track_ts))
                self.last_track_ts = now_t
                conf_th = float(det_cfg["confidence_threshold"])
                phase = 0.5 - 0.5 * math.cos(now_t * 1.1)  # 平滑往返交叉，无瞬移回跳
                obs_list: List[TrackObs] = []

                if self.sim_scenario == "crossing":
                    # 高速同类交叉遮挡场景：两个同类别 person 目标（外观特征不同）反向高速交叉，
                    # 并在中心段模拟短暂遮挡掉帧，验证 DynamicTracker 不串 ID。
                    pan_x = 18.0 * math.sin(now_t * 2.1)
                    pan_y = 10.0 * math.cos(now_t * 1.6)
                    ax = 0.14 + 0.72 * phase
                    ay = 0.48 + 0.03 * math.sin(now_t * 3.0)
                    bx = 0.86 - 0.72 * phase
                    by = 0.50 - 0.03 * math.cos(now_t * 2.7)
                    occluded_a = (0.45 < phase < 0.53)
                    raw_items = []
                    if not occluded_a:
                        raw_items.append((0, 0.89, ax, ay, 0.09, 0.28, [0.95, 0.10, 0.05, 0.0]))
                    raw_items.append((0, 0.86, bx, by, 0.09, 0.28, [0.05, 0.10, 0.95, 0.0]))
                    raw_items.append((6 if len(classes) > 6 else 0, 0.72, 0.58, 0.34, 0.11, 0.15, [0.1, 0.9, 0.1, 0.2]))
                    # 远距离弱目标（临界分 0.19，置于中心区以同时覆盖全画幅与 640×640 居中裁剪演示 NEAR_MISS_BELOW_CONF）
                    raw_items.append((0, 0.19, 0.44 + 0.04 * math.sin(now_t * 0.8), 0.62, 0.06, 0.14, [0.3, 0.3, 0.3, 0.1]))
                else:
                    pan_x, pan_y = 0.0, 0.0
                    raw_items = [
                        (0, 0.87, 0.42 + 0.14 * math.sin(now_t * 0.9), 0.48 + 0.08 * math.cos(now_t * 0.7), 0.12, 0.34, [0.9, 0.1, 0.1, 0.0]),
                        (6 if len(classes) > 6 else 0, 0.74, 0.68 + 0.05 * math.cos(now_t * 0.5), 0.58, 0.16, 0.22, [0.1, 0.9, 0.1, 0.1]),
                        (2 if len(classes) > 2 else 0, 0.21, 0.22, 0.36 + 0.07 * math.sin(now_t * 0.6), 0.10, 0.14, [0.1, 0.1, 0.9, 0.1]),
                    ]

                for cid, score, cx_n, cy_n, w_n, h_n, feat in raw_items:
                    if allowed and cid not in allowed:
                        continue
                    cx_px = cx_n * src_w + pan_x
                    cy_px = cy_n * src_h + pan_y
                    x1 = max(roi.x, cx_px - w_n * src_w * 0.5)
                    y1 = max(roi.y, cy_px - h_n * src_h * 0.5)
                    x2 = min(roi.x + roi.width, cx_px + w_n * src_w * 0.5)
                    y2 = min(roi.y + roi.height, cy_px + h_n * src_h * 0.5)
                    if x2 <= x1 + 4 or y2 <= y1 + 4:
                        continue
                    if score < conf_th:
                        if score >= 0.10:
                            near_miss_boxes.append({
                                "x1": round(x1, 2),
                                "y1": round(y1, 2),
                                "x2": round(x2, 2),
                                "y2": round(y2, 2),
                                "score": round(score, 3),
                                "class_id": cid,
                                "class_name": classes[cid],
                            })
                        continue
                    obs_list.append(TrackObs(x1, y1, x2, y2, score, cid, classes[cid], feat))

                trk_cfg = self.cfg.get("tracker", {})
                if trk_cfg.get("enabled", True):
                    self.tracker.high_conf = float(trk_cfg.get("high_conf_threshold", 0.50))
                    self.tracker.low_conf = float(trk_cfg.get("low_conf_threshold", 0.12))
                    self.tracker.appearance_weight = float(trk_cfg.get("appearance_weight", 0.42))
                    self.tracker.max_coast_frames = int(trk_cfg.get("max_coast_frames", 18))
                    self.tracker.coast_velocity_decay = float(trk_cfg.get("coast_velocity_decay", 0.95))
                    boxes = self.tracker.update(obs_list, dt_sec=dt)
                else:
                    self.tracker.reset()
                    boxes = [
                        {
                            "x1": round(o.x1, 2),
                            "y1": round(o.y1, 2),
                            "x2": round(o.x2, 2),
                            "y2": round(o.y2, 2),
                            "score": round(o.score, 4),
                            "class_id": o.class_id,
                            "class_name": o.class_name,
                            "track_id": 0,
                            "is_locked_target": False,
                            "is_predicted": False,
                        }
                        for o in obs_list
                    ]
            else:
                self.tracker.reset()
                # G05: 暂停、未锁信号或首绑门控阻断时整帧失效（frame_id=0、清零 roi_px/letterbox 与模型摘要）
                return {
                    "frame_id": 0,
                    "signal_generation": self.signal_gen,
                    "hdmi_locked": bool(self.hdmi_locked),
                    "monotonic_ts_ns": time.monotonic_ns(),
                    "simulated": True,
                    "vision_instance_id": self.vision_instance_id,
                    "sim_scenario": self.sim_scenario,
                    "lock_state": self.tracker.lock_state,
                    "locked_track_id": self.tracker.locked_id,
                    "source_width": 0,
                    "source_height": 0,
                    "model_id": "",
                    "model_sha256": "",
                    "model_manifest_sha256": "",
                    "preprocess_path": "unverified",
                    "roi_px": {"x": 0, "y": 0, "width": 0, "height": 0},
                    "letterbox": {"input_width": 0, "input_height": 0, "scale": 0.0, "pad_x": 0.0, "pad_y": 0.0},
                    "boxes": [],
                    "near_miss_boxes": [],
                    "timings_ms": {
                        "capture_wait_ms": 0.0,
                        "queue_wait_ms": 0.0,
                        "preprocess_ms": 0.0,
                        "infer_ms": 0.0,
                        "postprocess_ms": 0.0,
                        "board_total_ms": 0.0,
                    },
                }

            return {
                "frame_id": fid,
                "signal_generation": self.signal_gen,
                "hdmi_locked": bool(self.hdmi_locked),
                "monotonic_ts_ns": time.monotonic_ns(),
                "simulated": True,
                "vision_instance_id": self.vision_instance_id,
                "sim_scenario": self.sim_scenario,
                "lock_state": self.tracker.lock_state,
                "locked_track_id": self.tracker.locked_id,
                "source_width": src_w,
                "source_height": src_h,
                "model_id": active_model["id"],
                "model_sha256": active_sha,
                "model_manifest_sha256": active_msha,
                "preprocess_path": "simulated",
                "roi_px": {"x": roi.x, "y": roi.y, "width": roi.width, "height": roi.height},
                "letterbox": {
                    "input_width": lb.input_width,
                    "input_height": lb.input_height,
                    "scale": round(lb.scale, 6),
                    "pad_x": round(lb.pad_x, 3),
                    "pad_y": round(lb.pad_y, 3),
                },
                "boxes": boxes,
                "near_miss_boxes": near_miss_boxes,
                "timings_ms": {
                    "capture_wait_ms": 0.0,
                    "queue_wait_ms": 0.0,
                    "preprocess_ms": 0.0,
                    "infer_ms": 0.0,
                    "postprocess_ms": 0.0,
                    "board_total_ms": 0.0,
                },
            }

    def render_preview_jpeg(self, frame: dict[str, Any]) -> bytes:
        if not HAS_PILLOW:
            return b""
        pw, ph = int(self.cfg["preview"]["width"]), int(self.cfg["preview"]["height"])
        pw = min(960, max(640, pw))
        ph = int(pw * 9 / 16)
        sx = pw / max(1, int(frame.get("source_width") or 1920))
        sy = ph / max(1, int(frame.get("source_height") or 1080))

        img = Image.new("RGB", (pw, ph), (16, 22, 20))
        draw = ImageDraw.Draw(img)
        # 背景网格
        for gx in range(0, pw, 64):
            draw.line((gx, 0, gx, ph), fill=(26, 36, 33))
        for gy in range(0, ph, 64):
            draw.line((0, gy, pw, gy), fill=(26, 36, 33))

        # ROI 区域框
        roi = frame["roi_px"]
        rx1, ry1 = int(roi["x"] * sx), int(roi["y"] * sy)
        rx2, ry2 = int((roi["x"] + roi["width"]) * sx), int((roi["y"] + roi["height"]) * sy)
        draw.rectangle((rx1, ry1, rx2, ry2), outline=(88, 198, 152), width=2)

        # 检测框
        for b in frame["boxes"]:
            x1, y1, x2, y2 = int(b["x1"] * sx), int(b["y1"] * sy), int(b["x2"] * sx), int(b["y2"] * sy)
            draw.rectangle((x1, y1, x2, y2), outline=(255, 194, 71), width=2)
            label = f"{b['class_name']} {b['score']:.2f}"
            draw.rectangle((x1, max(0, y1 - 18), x1 + len(label) * 7 + 8, y1), fill=(255, 194, 71))
            draw.text((x1 + 4, max(0, y1 - 16)), label, fill=(18, 22, 20))

        # 显式模拟标识横幅（不可省略）
        draw.rectangle((0, 0, pw, 26), fill=(180, 62, 34))
        draw.text((10, 7), f"SIMULATED PREVIEW (NOT BOARD LIVE) | FRAME #{frame['frame_id']} | GEN #{frame['signal_generation']}", fill=(255, 255, 255))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(self.cfg["preview"]["jpeg_quality"]))
        return buf.getvalue()

    def read_usb_matrix(self) -> List[dict[str, str]]:
        path = os.path.join(REPO_ROOT, "docs", "USB_MATRIX.csv")
        if not os.path.isfile(path):
            return []
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _ensure_ota_sim_fixture(self) -> None:
        """在开发机沙盒生成 v1.0.0 模拟安装目录与 v1.1.0 真实差分发布包，便于离线体验省流更新。"""
        manifest_file = os.path.join(self.ota_repo_dir, "update-manifest.json")
        if os.path.isfile(manifest_file) and os.path.isfile(os.path.join(self.ota_install_dir, "VERSION")):
            self.ota_state["current_version"] = self._read_ota_version()
            self.ota_state["snapshots"] = self._list_ota_snapshots()
            return

        os.makedirs(os.path.join(self.ota_install_dir, "bin"), exist_ok=True)
        os.makedirs(os.path.join(self.ota_install_dir, "web", "dist"), exist_ok=True)
        os.makedirs(self.ota_backup_dir, exist_ok=True)

        # 用固定种子伪随机数据 + 零字节边界构造不可过度 gzip 的二进制载荷，真实展示 CDC 块级差分效果
        rng = random.Random(20261219)

        def make_bin_blob(chunks: int, chunk_size: int = 4096) -> bytes:
            parts = []
            for _ in range(chunks):
                parts.append(rng.randbytes(chunk_size - 2))
                parts.append(b"\x01\x00")
            return b"".join(parts)

        ctl_v1 = make_bin_blob(96)      # ~384 KB 未改动大文件
        vision_v1 = make_bin_blob(120)  # ~480 KB 仅中间改动 4 KB 并插入 37 字节位移
        mtk_v1 = make_bin_blob(32)      # ~128 KB 未改动
        web_v1 = ("/* Mt血手算力盒子系统 UI v1.0.0 */\n" + "const cfg={};".join([f"k{i}={i};\n" for i in range(400)])).encode("utf-8")

        with open(os.path.join(self.ota_install_dir, "bin", "aiyolo-ctl"), "wb") as f:
            f.write(ctl_v1)
        with open(os.path.join(self.ota_install_dir, "bin", "aiyolo-vision"), "wb") as f:
            f.write(vision_v1)
        with open(os.path.join(self.ota_install_dir, "bin", "aiyolo-mtkmbox"), "wb") as f:
            f.write(mtk_v1)
        with open(os.path.join(self.ota_install_dir, "web", "dist", "app.js"), "wb") as f:
            f.write(web_v1)
        with open(os.path.join(self.ota_install_dir, "VERSION"), "w", encoding="utf-8") as f:
            f.write("1.0.0\n")

        # 构造 v1.1.0 发布源目录并调用真实 ota_updater.py publish 生成差分补丁
        v2_src = os.path.join(self.state_dir, "ota_sim", "v1_1_0_src")
        os.makedirs(os.path.join(v2_src, "bin"), exist_ok=True)
        os.makedirs(os.path.join(v2_src, "web", "dist"), exist_ok=True)
        # aiyolo-ctl 与 aiyolo-mtkmbox 完全未改（0 B）；aiyolo-vision 中间插入 37B 并微调 2KB；web/dist/app.js 小改
        vision_v2 = vision_v1[: 200 * 1024] + b"AIYOLO_V110_HOTFIX_OFFSET_SHIFT_37B!!" + rng.randbytes(2048) + vision_v1[202 * 1024 :]
        web_v2 = web_v1.replace(b"v1.0.0", b"v1.1.0") + b"\n// MTKMBOX incremental update demo\n"

        with open(os.path.join(v2_src, "bin", "aiyolo-ctl"), "wb") as f:
            f.write(ctl_v1)
        with open(os.path.join(v2_src, "bin", "aiyolo-vision"), "wb") as f:
            f.write(vision_v2)
        with open(os.path.join(v2_src, "bin", "aiyolo-mtkmbox"), "wb") as f:
            f.write(mtk_v1)
        with open(os.path.join(v2_src, "web", "dist", "app.js"), "wb") as f:
            f.write(web_v2)

        script = os.path.join(REPO_ROOT, "scripts", "board", "ota_updater.py")
        subprocess.run(
            [
                sys.executable,
                script,
                "publish",
                "--prev-dir", self.ota_install_dir,
                "--new-dir", v2_src,
                "--out-dir", self.ota_repo_dir,
                "--version", "1.1.0",
                "--channel", "stable",
                "--notes", "1) 优化高速目标跟踪与 YOLO26 直接回归解码；2) 升级 MTKMBOX 控制台与增量省流引擎（开发机沙盒演示包）",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        shutil.rmtree(v2_src, ignore_errors=True)
        self.ota_state["current_version"] = self._read_ota_version()
        self.ota_state["snapshots"] = self._list_ota_snapshots()

    def _read_ota_version(self) -> str:
        vf = os.path.join(self.ota_install_dir, "VERSION")
        if os.path.isfile(vf):
            with open(vf, "r", encoding="utf-8") as f:
                return f.read().strip() or "1.0.0"
        return "1.0.0"

    def _list_ota_snapshots(self) -> List[dict[str, Any]]:
        if not os.path.isdir(self.ota_backup_dir):
            return []
        items = []
        for name in sorted(os.listdir(self.ota_backup_dir), reverse=True):
            meta_p = os.path.join(self.ota_backup_dir, name, "snapshot.json")
            if os.path.isfile(meta_p):
                try:
                    with open(meta_p, "r", encoding="utf-8") as f:
                        items.append(json.load(f))
                except Exception:
                    pass
        return items[:10]

    def _resolve_sim_ota_manifest_url(self, requested_url: str) -> str:
        url = (requested_url or self.cfg.get("ota", {}).get("manifest_url", "")).strip()
        if not url or "update.mtkmbox.com" in url or "hmenk01.github.io/aiyolo-ota" in url or "mtkmbox-mtbloody.github.io/aiyolo-ota" in url or "aiyolo-ota.pages.dev" in url:
            return os.path.join(self.ota_repo_dir, "update-manifest.json")
        return url

    def get_wifi_status(self) -> dict[str, Any]:
        with self.lock:
            hostname = str(self.cfg.get("network", {}).get("hostname") or "mtbox")
            fallback_ip = str(self.cfg.get("network", {}).get("fallback_wired_ip") or "192.168.168.50")
            return {
                "simulated": True,
                "fixed_url": f"http://{hostname}.local",
                "alt_port_url": f"http://{hostname}.local:8080",
                "fallback_wired_ip": fallback_ip,
                "hostname": hostname,
                "eth_iface": str(self.cfg.get("network", {}).get("interface") or "eth0"),
                "eth_ips": ["192.168.1.88/24 (模拟 DHCP)", f"{fallback_ip}/24 (直连备用)"],
                "nmcli_available": True,
                "wifi_hardware_present": True,
                "wifi_iface": "wlan0 (模拟)",
                "wifi_connected": bool(self.sim_wifi_ssid),
                "wifi_ssid": self.sim_wifi_ssid,
                "wifi_signal": self.sim_wifi_signal,
                "wifi_ips": [f"{self.sim_wifi_ip}/24 (模拟)"] if self.sim_wifi_ip else [],
                "saved_profiles": list(self.sim_wifi_saved),
                "hardware_note": "开发机模拟模式：实板需为香橙派 5 Plus 加装 M.2 E-Key Wi-Fi 模块（如 AP6275P / AX210）或免驱 USB Wi-Fi 网卡，配网后即可拔掉网线并继续访问当前局域网地址。",
            }

    def scan_wifi(self) -> dict[str, Any]:
        with self.lock:
            nets = [
                {**n, "connected": (n["ssid"] == self.sim_wifi_ssid)}
                for n in self.sim_wifi_scan_list
            ]
            if self.sim_wifi_ssid and not any(n["ssid"] == self.sim_wifi_ssid for n in nets):
                nets.insert(0, {"ssid": self.sim_wifi_ssid, "signal": self.sim_wifi_signal, "security": "WPA2", "band": "5GHz", "connected": True})
            return {"simulated": True, "wifi_iface": "wlan0 (模拟)", "networks": nets}

    def connect_wifi(self, ssid: str, password: str, hidden: bool = False) -> Tuple[int, dict[str, Any]]:
        clean_ssid = ssid.strip()
        if not clean_ssid or len(clean_ssid) > 64:
            return 400, {"error": "Wi-Fi 名称 (SSID) 不能为空且不超过 64 字符"}
        if password and len(password) < 8:
            return 400, {"error": "WPA2/WPA3 Wi-Fi 密码通常至少 8 位（开放热点请留空）"}
        with self.lock:
            self.sim_wifi_ssid = clean_ssid
            self.sim_wifi_ip = "192.168.1.156"
            hit = next((n for n in self.sim_wifi_scan_list if n["ssid"] == clean_ssid), None)
            self.sim_wifi_signal = int(hit["signal"]) if hit else 82
            if not any(p["name"] == clean_ssid for p in self.sim_wifi_saved):
                self.sim_wifi_saved.insert(0, {"name": clean_ssid, "autoconnect": True})
            hostname = str(self.cfg.get("network", {}).get("hostname") or "mtbox")
            # 严禁记录明文 Wi-Fi 密码
            self.add_log("info", "wifi", f"[模拟] 已连接 Wi-Fi「{clean_ssid}」(hidden={hidden}) 并设为开机自动重连")
            return 200, {
                "ok": True,
                "simulated": True,
                "ssid": clean_ssid,
                "wifi_iface": "wlan0 (模拟)",
                "wifi_ips": [f"{self.sim_wifi_ip}/24 (模拟)"],
                "fixed_url": f"http://{hostname}.local",
                "message": f"[模拟] 已连接 Wi-Fi「{clean_ssid}」并开启开机自动重连，拔掉网线后可继续访问 http://{hostname}.local",
            }

    def forget_wifi(self, name: str) -> Tuple[int, dict[str, Any]]:
        clean = name.strip()
        if not clean:
            return 400, {"error": "请指定要删除的 Wi-Fi 名称"}
        with self.lock:
            before = len(self.sim_wifi_saved)
            self.sim_wifi_saved = [p for p in self.sim_wifi_saved if p["name"] != clean]
            if self.sim_wifi_ssid == clean:
                self.sim_wifi_ssid = ""
                self.sim_wifi_ip = ""
                self.sim_wifi_signal = 0
            if len(self.sim_wifi_saved) == before:
                return 404, {"error": "未找到该已保存 Wi-Fi 配置"}
            self.add_log("info", "wifi", f"[模拟] 已忘记 Wi-Fi 配置: {clean}")
            return 200, {"ok": True, "simulated": True, "deleted": clean}

    def build_safe_diagnostics_locked(self) -> dict[str, Any]:
        cfg = self.cfg
        det = cfg.get("detection", {})
        roi = det.get("roi", {})
        active_id = str(det.get("active_model_id", ""))
        active_model = self._resolve_confirmed_active_model_locked()
        diag: dict[str, Any] = {
            "app_version": self._read_ota_version(),
            "config_version": int(cfg.get("config_version", 1)),
            "log_level": str(cfg.get("system", {}).get("log_level", "info")),
            "uptime_sec": int(time.monotonic() - self.start_time),
            "active_model_id": active_id,
            "active_model_sha256": str(active_model.get("sha256", "")).lower() if active_model else str(det.get("active_model_sha256", "")),
            "active_model_manifest_sha256": str(active_model.get("manifest_sha256", "")).lower() if active_model else str(det.get("active_model_manifest_sha256", "")),
            "active_model_arch": str(active_model.get("arch", "")) if active_model else "",
            "model_input": (
                f"{active_model['input']['width']}x{active_model['input']['height']} "
                f"{active_model['input']['color_order']} {active_model['input']['dtype']}"
                if active_model else "--"
            ),
            "model_quant": str(active_model["quantization"]["mode"]) if active_model else "--",
            "model_layout": str(active_model.get("output_layout", "--")) if active_model else "--",
            "model_decoder": str(active_model.get("decoder_version", "--")) if active_model else "--",
            "confidence_threshold": float(det.get("confidence_threshold", 0.25)),
            "nms_iou_threshold": float(det.get("nms_iou_threshold", 0.45)),
            "roi_summary": f"{roi.get('mode', 'full')}({roi.get('x', 0)},{roi.get('y', 0)},{roi.get('width', 1)},{roi.get('height', 1)})",
            "hdmi_locked": bool(self.hdmi_locked),
            "hdmi_timing": "1920x1080 @ 60.00 Hz (模拟)" if self.hdmi_locked else "未锁定",
            "pixel_format": "NV12 (模拟)",
            "preprocess_path": "simulated",
            "fps_summary": "0.0 / 0.0 / 0.0 (模拟)",
            "dropped_summary": "0 / 0 / 0",
            "vision_last_error": "无（模拟模式）",
            "mtkmbox_protocol": str(cfg.get("mtkmbox", {}).get("protocol", "makcu_ascii")),
            "mtkmbox_baud_rate": int(cfg.get("mtkmbox", {}).get("baud_rate", 115200)),
            "mtkmbox_last_error": "无（模拟模式）",
            "simulated": True,
        }
        return sanitize_diagnostics(diag)

    def _read_feedback_bucket(self, directory: str) -> List[dict[str, Any]]:
        if not os.path.isdir(directory):
            return []
        items: List[dict[str, Any]] = []
        for fn in os.listdir(directory):
            if not fn.endswith(".json"):
                continue
            p = os.path.join(directory, fn)
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, dict):
                    items.append(obj)
            except Exception:
                pass
        return items

    def list_feedback(self) -> dict[str, Any]:
        with self.lock:
            inbox = self._read_feedback_bucket(self.fb_inbox_dir)
            quar = self._read_feedback_bucket(self.fb_quarantine_dir)
            all_items = sorted(inbox + quar, key=lambda x: str(x.get("created_at", "")), reverse=True)[:50]
            return {
                "simulated": True,
                "reports": all_items,
                "inbox_count": len(inbox),
                "quarantined_count": len(quar),
                "diagnostics_preview": self.build_safe_diagnostics_locked(),
                "recent_logs_count": len(self.logs),
            }

    def get_diagnostic_copy_bundle(self) -> dict[str, Any]:
        with self.lock:
            diag = self.build_safe_diagnostics_locked()
            recent = sanitize_recent_logs(list(self.logs), limit=20)
        dummy = {
            "report_id": "diag-snapshot",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "category": "diagnostic_snapshot",
            "severity": "info",
            "quarantined": False,
            "untrusted_user_fields": {
                "title": "快速调试诊断快照（请在此补充您的具体问题现象）",
                "actual": "（请在此填写具体表现，例如某场景漏检/误检/串口无响应等）",
            },
            "diagnostics": diag,
            "recent_logs": recent,
        }
        return {
            "simulated": True,
            "diagnostics": diag,
            "recent_logs": recent,
            "copyable_text": format_copyable_ticket(dummy),
        }

    def submit_feedback(self, payload: dict[str, Any]) -> Tuple[int, dict[str, Any]]:
        with self.lock:
            now = time.monotonic()
            self.fb_submit_stamps = [t for t in self.fb_submit_stamps if now - t < 300.0]
            if len(self.fb_submit_stamps) >= 5:
                return 429, {"error": "提交过于频繁（5 分钟内最多 5 条工单），请稍后再试"}
            diag = self.build_safe_diagnostics_locked()
            logs_copy = list(self.logs)
            report, err = build_isolated_feedback_report(payload, diag, logs_copy)
            if err or report is None:
                return 400, {"error": err or "反馈内容校验失败"}
            self.fb_submit_stamps.append(now)

            target_dir = self.fb_quarantine_dir if report["quarantined"] else self.fb_inbox_dir
            dst = os.path.join(target_dir, f"{report['report_id']}.json")
            self._write_atomic(dst, report)
            if report["quarantined"]:
                self.add_log(
                    "warn",
                    "feedback",
                    f"反馈工单 {report['report_id']} 命中安全规则({','.join(report['risk_flags'])})，已去活并移入独立隔离区",
                )
            else:
                self.add_log("info", "feedback", f"已登记安全清洗反馈工单: {report['report_id']} ({report['category']})")
            return 201, {"ok": True, "simulated": True, "report": report}

    def export_feedback_ai_safe(self) -> dict[str, Any]:
        with self.lock:
            inbox = self._read_feedback_bucket(self.fb_inbox_dir)
            quar = self._read_feedback_bucket(self.fb_quarantine_dir)
        return build_ai_safe_export_bundle(inbox + quar, include_quarantined=False)

    def get_debug_capture_status(self) -> dict[str, Any]:
        with self.lock:
            rec = self.debug_cap_recording
            meta = dict(self.debug_cap_meta)
        return {
            "simulated": True,
            "recording": rec,
            "mode": meta.get("mode", ""),
            "elapsed_sec": meta.get("elapsed_sec", 0.0),
            "duration_sec": meta.get("duration_sec", 10.0),
            "frames_analyzed": meta.get("frames_analyzed", 0),
            "keyframes_saved": meta.get("keyframes_saved", 0),
            "max_keyframes": MAX_KEYFRAME_PAIRS,
            "image_mode": "raw_and_overlay",
            "sessions": list_debug_sessions(self.debug_cap_dir),
        }

    def start_debug_capture(self, mode: str = "single", duration_sec: float = 10.0) -> Tuple[int, dict[str, Any]]:
        clean_mode = "single" if mode == "single" else "window_10s"
        dur = max(1.0, min(10.0, float(duration_sec or 10.0)))
        with self.lock:
            if self.debug_cap_recording:
                return 409, {"error": "已有异常抓拍会话正在进行，请等待结束或先手动停止"}
            diag = self.build_safe_diagnostics_locked()
            roi_mode = str(self.cfg.get("detection", {}).get("roi", {}).get("mode", "full"))
            if clean_mode == "single":
                sess = DebugCaptureSession(self.debug_cap_dir, "single", diag, roi_mode=roi_mode)
                logs_snap = list(self.logs)
            else:
                self.debug_cap_recording = True
                self.debug_cap_stop_ev.clear()
                self.debug_cap_meta = {
                    "mode": "window_10s",
                    "elapsed_sec": 0.0,
                    "duration_sec": dur,
                    "frames_analyzed": 0,
                    "keyframes_saved": 0,
                }

        if clean_mode == "single":
            frame = self.current_detection_frame()
            sess.ingest_frame(frame, force_save=True)
            summary = sess.finalize(logs_snap)
            with self.lock:
                self.add_log(
                    "info",
                    "debug-capture",
                    f"单帧双图抓拍完成: {summary['session_id']} ({summary['zip_size_bytes']} B)",
                )
            return 200, {"ok": True, "simulated": True, "session": summary, **self.get_debug_capture_status()}

        def _cap_worker() -> None:
            with self.lock:
                diag_w = self.build_safe_diagnostics_locked()
                roi_m = str(self.cfg.get("detection", {}).get("roi", {}).get("mode", "full"))
            sess_w = DebugCaptureSession(self.debug_cap_dir, "window_10s", diag_w, roi_mode=roi_m)
            t0 = time.monotonic()
            try:
                while not self.debug_cap_stop_ev.is_set():
                    elapsed = time.monotonic() - t0
                    if elapsed >= dur:
                        break
                    frm = self.current_detection_frame()
                    sess_w.ingest_frame(frm)
                    with self.lock:
                        self.debug_cap_meta["elapsed_sec"] = round(elapsed, 2)
                        self.debug_cap_meta["frames_analyzed"] = sess_w.analyzer.frames_analyzed
                        self.debug_cap_meta["keyframes_saved"] = len(sess_w.keyframes)
                    time.sleep(0.18)
                with self.lock:
                    logs_w = list(self.logs)
                summary_w = sess_w.finalize(logs_w)
                with self.lock:
                    self.add_log(
                        "info",
                        "debug-capture",
                        f"10秒异常抓拍完成: {summary_w['session_id']}（分析 {summary_w['frames_analyzed']} 帧，保留 {summary_w['keyframe_pairs_saved']} 组双图，压缩包 {summary_w['zip_size_bytes']} B）",
                    )
            finally:
                with self.lock:
                    self.debug_cap_recording = False
                    self.debug_cap_meta["elapsed_sec"] = round(min(dur, time.monotonic() - t0), 2)

        threading.Thread(target=_cap_worker, daemon=True).start()
        return 202, {"ok": True, "simulated": True, **self.get_debug_capture_status()}

    def stop_debug_capture(self) -> dict[str, Any]:
        self.debug_cap_stop_ev.set()
        return self.get_debug_capture_status()

    def delete_debug_capture(self, session_id: str) -> Tuple[int, dict[str, Any]]:
        if not re.match(r"^cap-[a-f0-9]{12}$", session_id):
            return 400, {"error": "非法会话 ID"}
        target = self.debug_cap_dir / session_id
        if not target.is_dir():
            return 404, {"error": "会话不存在"}
        shutil.rmtree(target, ignore_errors=True)
        return 200, {"ok": True}

    def get_ota_status(self) -> dict[str, Any]:
        with self.lock:
            self.ota_state["current_version"] = self._read_ota_version()
            self.ota_state["snapshots"] = self._list_ota_snapshots()
            return {
                **self.ota_state,
                "logs": list(self.ota_state.get("logs", [])),
                "snapshots": list(self.ota_state.get("snapshots", [])),
            }

    def check_ota_update(self, requested_url: str = "") -> Tuple[int, dict[str, Any]]:
        with self.lock:
            if self.ota_running:
                return 409, {"error": "已有增量更新任务正在执行，请稍候"}
            manifest_url = self._resolve_sim_ota_manifest_url(requested_url)

        script = os.path.join(REPO_ROOT, "scripts", "board", "ota_updater.py")
        proc = subprocess.run(
            [sys.executable, script, "check", "--install-dir", self.ota_install_dir, "--manifest-url", manifest_url],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
            return 502, {"error": f"检查更新失败: {err_msg}"}

        plan = json.loads(proc.stdout)
        with self.lock:
            self.ota_state["current_version"] = self._read_ota_version()
            self.ota_state["last_checked_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self.ota_state["etag"] = str(plan.get("etag", ""))
            self.ota_state["plan"] = plan
            if plan.get("has_update"):
                self.ota_state["message"] = (
                    f"发现新版本 {plan['target_version']}：仅需下载 {plan['incremental_download_bytes']} B"
                    f"（全量 {plan['full_package_bytes']} B，节省 {plan['saved_pct']}% 服务器流量）"
                )
            else:
                self.ota_state["message"] = f"当前已是最新版本 {self.ota_state['current_version']}（0 B 流量）"
            self.add_log("info", "ota", self.ota_state["message"])
            return 200, {**self.ota_state, "logs": list(self.ota_state["logs"]), "snapshots": self._list_ota_snapshots()}

    def _run_ota_worker(self, cmd: List[str], label: str) -> None:
        try:
            with subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as proc:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    with self.lock:
                        try:
                            ev = json.loads(line)
                            if isinstance(ev, dict) and "message" in ev:
                                if "progress" in ev:
                                    self.ota_state["progress"] = int(ev["progress"])
                                if "stage" in ev:
                                    self.ota_state["stage"] = str(ev["stage"])
                                self.ota_state["message"] = str(ev["message"])
                                self.ota_state["logs"].append(str(ev["message"]))
                            else:
                                self.ota_state["logs"].append(line)
                        except json.JSONDecodeError:
                            self.ota_state["logs"].append(line)
                        self.ota_state["logs"] = self.ota_state["logs"][-80:]
                rc = proc.wait()
            with self.lock:
                self.ota_state["current_version"] = self._read_ota_version()
                self.ota_state["snapshots"] = self._list_ota_snapshots()
                if rc == 0:
                    self.ota_state["status"] = "succeeded"
                    self.ota_state["progress"] = 100
                    self.ota_state["stage"] = "done"
                    self.ota_state["plan"] = None
                    self.add_log("info", "ota", f"{label}成功：{self.ota_state['message']}")
                else:
                    self.ota_state["status"] = "failed"
                    self.ota_state["stage"] = "error"
                    self.add_log("warn", "ota", f"{label}失败：{self.ota_state['message']}")
        except Exception as exc:
            with self.lock:
                self.ota_state["status"] = "failed"
                self.ota_state["stage"] = "error"
                self.ota_state["message"] = f"{label}异常: {exc}"
                self.ota_state["logs"].append(self.ota_state["message"])
        finally:
            with self.lock:
                self.ota_running = False
                self.ota_state["running"] = False

    def apply_ota_update(self, requested_url: str = "") -> Tuple[int, dict[str, Any]]:
        with self.lock:
            if self.ota_running:
                return 409, {"error": "已有增量更新任务正在执行，请勿重复提交"}
            manifest_url = self._resolve_sim_ota_manifest_url(requested_url)
            self.ota_running = True
            self.ota_state["running"] = True
            self.ota_state["status"] = "updating"
            self.ota_state["progress"] = 5
            self.ota_state["stage"] = "starting"
            self.ota_state["message"] = "正在启动省流增量更新..."
            self.ota_state["logs"] = ["开始执行省流增量更新（开发机沙盒）"]

        script = os.path.join(REPO_ROOT, "scripts", "board", "ota_updater.py")
        cmd = [
            sys.executable,
            script,
            "apply",
            "--install-dir", self.ota_install_dir,
            "--manifest-url", manifest_url,
            "--backup-dir", self.ota_backup_dir,
        ]
        threading.Thread(target=self._run_ota_worker, args=(cmd, "增量更新"), daemon=True).start()
        return 202, self.get_ota_status()

    def rollback_ota_update(self, snapshot: str = "") -> Tuple[int, dict[str, Any]]:
        snaps = self._list_ota_snapshots()
        if not snaps:
            return 400, {"error": "暂无可回滚的更新快照"}
        target = (snapshot or snaps[0]["snapshot"]).strip()
        if "/" in target or "\\" in target or ".." in target:
            return 400, {"error": "非法快照名"}
        snap_dir = os.path.join(self.ota_backup_dir, target)
        if not os.path.isdir(snap_dir):
            return 404, {"error": "指定快照不存在"}

        with self.lock:
            if self.ota_running:
                return 409, {"error": "已有更新任务正在执行"}
            self.ota_running = True
            self.ota_state["running"] = True
            self.ota_state["status"] = "updating"
            self.ota_state["progress"] = 10
            self.ota_state["stage"] = "rollback"
            self.ota_state["message"] = f"正在回滚至快照 {target}..."
            self.ota_state["logs"] = [self.ota_state["message"]]

        script = os.path.join(REPO_ROOT, "scripts", "board", "ota_updater.py")
        cmd = [
            sys.executable,
            script,
            "rollback",
            "--install-dir", self.ota_install_dir,
            "--snapshot-dir", snap_dir,
        ]
        threading.Thread(target=self._run_ota_worker, args=(cmd, "版本回滚"), daemon=True).start()
        return 202, self.get_ota_status()

    def list_convert_jobs(self) -> dict[str, Any]:
        with self.lock:
            return {
                "simulated": True,
                "running": self.convert_running,
                "jobs": [
                    {**j, "logs": list(j.get("logs", []))}
                    for j in self.convert_jobs
                ],
            }

    def submit_convert_upload(self, params: dict[str, Any], payload: bytes) -> Tuple[int, dict[str, Any]]:
        raw_name = os.path.basename(str(params.get("filename", "")).strip())
        ext = os.path.splitext(raw_name)[1].lower()
        if ext not in (".rknn", ".onnx", ".pt"):
            return 400, {"error": "仅支持上传 .rknn / .onnx / .pt 模型文件"}
        if not payload:
            return 400, {"error": "上传文件内容为空"}

        arch = str(params.get("arch", "yolo26")).strip().lower()
        if arch not in VALID_ARCHS:
            return 400, {"error": f"不支持的 YOLO 架构: {arch}"}

        precision = str(params.get("precision", "fp16")).strip().lower() or "fp16"
        if precision not in ("fp16", "int8"):
            return 400, {"error": "precision 仅支持 fp16 或 int8"}

        try:
            size = int(params.get("size", 640) or 640)
        except ValueError:
            return 400, {"error": "size 必须为整数"}
        if not is_valid_model_dimension(size):
            return 400, {"error": f"size 必须为 {MODEL_DIMENSION_RULE}"}

        color_order = (str(params.get("color_order", "RGB")).strip().upper() or "RGB")
        if color_order not in ("RGB", "BGR"):
            return 400, {"error": "color_order 仅支持 RGB 或 BGR"}

        layout = str(params.get("layout", "auto")).strip() or "auto"
        classes = str(params.get("classes", "person,target")).strip() or "person,target"
        end2end = str(params.get("end2end", "")).strip().lower() in ("1", "true", "yes")
        calib_dir = str(params.get("calibration_dir", "")).strip()
        calib_label = str(params.get("calibration_label", "")).strip()

        raw_id = str(params.get("id", "")).strip()
        if not raw_id:
            stem = re.sub(r"[^a-zA-Z0-9._-]+", "-", os.path.splitext(raw_name)[0]).strip("-.") or "model"
            raw_id = f"{stem}-{arch}-{precision}-{size}"[:56]
        if not re.match(r"^[a-zA-Z0-9._-]+$", raw_id):
            return 400, {"error": "模型 ID 仅允许字母、数字及 . _ -"}

        model_name = str(params.get("name", "")).strip() or f"{arch.upper()} {size} ({precision.upper()})"

        with self.lock:
            if self.convert_running:
                return 409, {"error": "已有模型转换任务正在运行，请等待当前任务完成后再提交"}
            self.convert_running = True

            job_id = "conv-" + secrets.token_hex(6)
            job: dict[str, Any] = {
                "job_id": job_id,
                "model_id": raw_id,
                "filename": raw_name,
                "arch": arch,
                "precision": precision,
                "size": size,
                "status": "running",
                "progress": 5,
                "stage": "queued",
                "message": f"已接收 {raw_name} ({len(payload)} 字节)，准备执行转换流水线...",
                "simulated": ext != ".rknn",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "finished_at": "",
                "logs": [f"收到上传文件 {raw_name} ({len(payload)} 字节)，架构={arch} 精度={precision} 尺寸={size}"],
            }
            self.convert_jobs.insert(0, job)
            self.convert_jobs = self.convert_jobs[:20]
            self.add_log("info", "models", f"开始异步模型转换任务 {job_id}: {raw_id} ({arch}/{precision})")

        upload_dir = os.path.join(self.state_dir, "uploads", job_id)
        os.makedirs(upload_dir, exist_ok=True)
        in_path = os.path.join(upload_dir, raw_name)
        with open(in_path, "wb") as f:
            f.write(payload)

        def _worker() -> None:
            script_path = os.path.join(REPO_ROOT, "scripts", "board", "convert_model.py")
            cmd = [
                sys.executable,
                script_path,
                "--input", in_path,
                "--output-dir", self.models_dir,
                "--id", raw_id,
                "--name", model_name,
                "--arch", arch,
                "--precision", precision,
                "--size", str(size),
                "--color-order", color_order,
                "--classes", classes,
                "--layout", layout,
                "--dry-run-sim",
            ]
            if end2end:
                cmd.append("--end2end")
            if calib_dir:
                cmd.extend(["--calibration-dir", calib_dir])
            if calib_label:
                cmd.extend(["--calibration-label", calib_label])

            try:
                with subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                ) as proc:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if not line:
                            continue
                        with self.lock:
                            try:
                                ev = json.loads(line)
                                if isinstance(ev, dict) and "message" in ev:
                                    if "progress" in ev:
                                        job["progress"] = int(ev["progress"])
                                    if "stage" in ev:
                                        job["stage"] = str(ev["stage"])
                                    job["message"] = str(ev["message"])
                                    if "simulated" in ev:
                                        job["simulated"] = bool(ev["simulated"])
                                    job["logs"].append(str(ev["message"]))
                                else:
                                    job["logs"].append(line)
                            except json.JSONDecodeError:
                                job["logs"].append(line)
                            job["logs"] = job["logs"][-80:]
                    rc = proc.wait()
                if rc != 0:
                    with self.lock:
                        job["status"] = "failed"
                        job["stage"] = "error"
                        job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        self.add_log("warn", "models", f"模型转换任务 {job_id} 失败: {job['message']}")
                    return

                manifest_path = os.path.join(self.models_dir, raw_id, "manifest.json")
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    manifest = json.load(mf)
                with self.lock:
                    existing = [m for m in self.models if m["id"] != raw_id]
                    entry = {
                        **manifest,
                        "valid": True,
                        "errors": [],
                        "simulated_weights": ext != ".rknn",
                        "trial_status": (
                            "直接导入 .rknn（已通过 SHA256，待上板 NPU 试跑）"
                            if ext == ".rknn"
                            else "离线仿真转换完成（不含真实 RK3588 权重，上板后自动调用 rknn-toolkit2 编译）"
                        ),
                    }
                    entry["manifest_sha256"] = self._canonical_manifest_sha256(entry)
                    existing.append(entry)
                    self.models = existing
                    job["status"] = "succeeded"
                    job["progress"] = 100
                    job["stage"] = "done"
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    self.add_log("info", "models", f"模型转换任务 {job_id} 完成并已登记: {raw_id}")
            except Exception as exc:
                with self.lock:
                    job["status"] = "failed"
                    job["stage"] = "error"
                    job["message"] = f"后台转换线程异常: {exc}"
                    job["logs"].append(job["message"])
                    job["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            finally:
                shutil.rmtree(upload_dir, ignore_errors=True)
                with self.lock:
                    self.convert_running = False

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        with self.lock:
            return 202, {"ok": True, "simulated": True, "job": {**job, "logs": list(job["logs"])}}

    def upload_calibration_zip(self, raw_label: str, payload: bytes) -> Tuple[int, dict[str, Any]]:
        label = (raw_label or "").strip() or time.strftime("cal-%Y%m%d-%H%M%S", time.gmtime())
        if not RE_CAL_LABEL.match(label):
            return 400, {"error": "校准集名称仅支持字母/数字/._-（≤48 字符）"}
        if not payload:
            return 400, {"error": "校准压缩包为空"}
        try:
            zf = zipfile.ZipFile(io.BytesIO(payload))
        except zipfile.BadZipFile:
            return 400, {"error": "仅支持标准 .zip 压缩包（内含 .jpg/.png 校准图）"}

        cal_root = os.path.join(self.state_dir, "calibration")
        target_dir = os.path.join(cal_root, label)
        os.makedirs(target_dir, exist_ok=True)

        saved = 0
        total_bytes = 0
        with zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if ".." in info.filename.replace("\\", "/").split("/") or info.filename.startswith(("/", "\\")):
                    shutil.rmtree(target_dir, ignore_errors=True)
                    return 400, {"error": "压缩包包含非法路径（已拦截 Zip-Slip）"}
                ext = os.path.splitext(info.filename)[1].lower()
                if ext not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue
                if saved >= 300:
                    break
                data = zf.read(info)
                if not data or len(data) > 8 * 1024 * 1024:
                    continue
                total_bytes += len(data)
                if total_bytes > 96 * 1024 * 1024:
                    shutil.rmtree(target_dir, ignore_errors=True)
                    return 400, {"error": "解压总体积超过 96 MB 上限"}
                saved += 1
                with open(os.path.join(target_dir, f"img_{saved:03d}{ext}"), "wb") as out_f:
                    out_f.write(data)

        if saved == 0:
            shutil.rmtree(target_dir, ignore_errors=True)
            return 400, {"error": "压缩包内未找到有效的 .jpg / .png / .bmp 校准图"}

        with self.lock:
            self.add_log("info", "models", f"已上传 INT8 校准图集 {label}（{saved} 张）")
        return 200, {
            "ok": True,
            "simulated": True,
            "calibration_label": label,
            "calibration_dir": target_dir,
            "image_count": saved,
            "total_bytes": total_bytes,
        }

    def run_static_test_image(self, payload: bytes) -> Tuple[int, dict[str, Any]]:
        if not payload:
            return 400, {"error": "上传的测试图片为空"}
        if not HAS_PILLOW:
            return 503, {"error": "开发机未安装 Pillow，无法解码测试图片"}
        try:
            img = Image.open(io.BytesIO(payload))
            fmt = (img.format or "unknown").lower()
            img = img.convert("RGB")
            w, h = img.size
        except Exception:
            return 400, {"error": "仅支持标准 JPEG / PNG 静态测试图"}

        with self.lock:
            cfg = self.cfg
            active_id = cfg["detection"]["active_model_id"]
            roi_cfg = cfg["detection"]["roi"]
            active_m = self._resolve_confirmed_active_model_locked()

        roi_px = compute_roi_px(
            w,
            h,
            str(roi_cfg.get("mode", "full")),
            float(roi_cfg.get("x", 0.0)),
            float(roi_cfg.get("y", 0.0)),
            float(roi_cfg.get("width", 1.0)),
            float(roi_cfg.get("height", 1.0)),
            int(roi_cfg.get("pixel_width", 320) or 320),
            int(roi_cfg.get("pixel_height", 320) or 320),
        )
        in_w = int(active_m["input"]["width"]) if active_m else 640
        in_h = int(active_m["input"]["height"]) if active_m else 640
        lb = compute_letterbox(roi_px.width, roi_px.height, in_w, in_h)

        # 生成单张带 ROI 与模拟检验框的叠加预览图（明确标注 SIMULATED）
        vis = img.copy()
        max_side = 720
        scale_vis = min(1.0, max_side / max(1, max(w, h)))
        if scale_vis < 1.0:
            vis = vis.resize((max(1, int(w * scale_vis)), max(1, int(h * scale_vis))))
        vw, vh = vis.size
        sx = vw / max(1, w)
        sy = vh / max(1, h)
        draw = ImageDraw.Draw(vis)
        rx1, ry1 = int(roi_px.x * sx), int(roi_px.y * sy)
        rx2, ry2 = int((roi_px.x + roi_px.width) * sx), int((roi_px.y + roi_px.height) * sy)
        draw.rectangle([rx1, ry1, max(rx1 + 2, rx2 - 1), max(ry1 + 2, ry2 - 1)], outline=(255, 96, 43), width=2)

        sim_box = {
            "x1": round(roi_px.x + roi_px.width * 0.30, 1),
            "y1": round(roi_px.y + roi_px.height * 0.22, 1),
            "x2": round(roi_px.x + roi_px.width * 0.62, 1),
            "y2": round(roi_px.y + roi_px.height * 0.78, 1),
            "score": 0.86,
            "class_id": 0,
            "class_name": (active_m["classes"][0] if active_m and active_m.get("classes") else "person"),
        }
        draw.rectangle(
            [int(sim_box["x1"] * sx), int(sim_box["y1"] * sy), int(sim_box["x2"] * sx), int(sim_box["y2"] * sy)],
            outline=(45, 212, 143),
            width=3,
        )
        draw.rectangle([0, 0, vw, 24], fill=(255, 96, 43))
        draw.text((8, 5), f"SIMULATED TEST ({w}x{h} -> {in_w}x{in_h} {active_m['input']['color_order'] if active_m else 'RGB'})", fill=(21, 9, 1))

        buf = io.BytesIO()
        vis.save(buf, format="JPEG", quality=82)
        preview_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return 200, {
            "ok": True,
            "simulated": True,
            "image_format": fmt,
            "image_width": w,
            "image_height": h,
            "roi_px": {"x": roi_px.x, "y": roi_px.y, "width": roi_px.width, "height": roi_px.height},
            "letterbox": {
                "input_width": lb.input_width,
                "input_height": lb.input_height,
                "scale": round(lb.scale, 6),
                "pad_x": round(lb.pad_x, 3),
                "pad_y": round(lb.pad_y, 3),
            },
            "model": {
                "active_model_id": active_id,
                "active_model_sha256": str(active_m.get("sha256", "")).lower() if active_m else "",
                "active_model_manifest_sha256": str(active_m.get("manifest_sha256", "")).lower() if active_m else "",
                "arch": active_m["arch"] if active_m else "unknown",
                "input": f"{in_w}x{in_h} {active_m['input']['color_order'] if active_m else 'RGB'}",
                "output_layout": active_m["output_layout"] if active_m else "unknown",
                "decoder_version": active_m["decoder_version"] if active_m else "unknown",
                "classes": active_m.get("classes", []) if active_m else [],
            },
            "boxes": [sim_box],
            "preview_data_url": preview_b64,
            "note": "开发机离线模拟验证：已核对真实图片尺寸、ROI 裁剪与 Letterbox 缩放参数（叠加框为模拟框，真实 NPU 推理需上板验证）。",
        }

    def run_selfcheck(self) -> dict[str, Any]:
        with self.lock:
            v_run = self.vision_running
            m_run = self.mtkmbox_running
            hdmi_ok = self.hdmi_locked
            mode = self.cfg.get("vision", {}).get("inference_mode", "single_core")
            threads = self.cfg.get("vision", {}).get("worker_threads", 1)
        items = [
            {"id": "npu", "label": "RK3588 NPU 驱动", "status": "warn", "detail": "当前为开发机离线模拟模式（待实板核验 /dev/rknpu）"},
            {"id": "rga", "label": "RGA 硬件预处理", "status": "warn", "detail": "待香橙派 5 Plus 实板核验 /dev/rga 零拷贝通道"},
            {"id": "hdmirx", "label": "HDMI IN 采集节点", "status": "ok" if hdmi_ok else "warn", "detail": "模拟 1080p60 锁定中" if hdmi_ok else "模拟 HDMI 已拔线"},
            {"id": "ch343", "label": "MT血手 CH343 串口", "status": "ok" if m_run else "warn", "detail": "模拟串口服务运行中（支持界面按键仿真）" if m_run else "模拟串口服务已停止"},
            {"id": "network", "label": "固定网址与 Wi-Fi 配网", "status": "ok", "detail": "已配置局域网主机名与备用直连 IP"},
            {"id": "services", "label": "视觉与串口守护进程", "status": "ok" if (v_run and m_run) else "warn", "detail": f"vision={'running' if v_run else 'stopped'} ({mode}/{threads}核), mtkmbox={'running' if m_run else 'stopped'}"},
            {"id": "memory", "label": "4GB 内存运行护栏", "status": "ok", "detail": ".pt 模型 4GB 内存保护已激活（常态实际内存占用待香橙派 5 Plus 实板测量）"},
            {"id": "ota_sig", "label": "OTA Ed25519 公钥验签", "status": "ok", "detail": "ota_updater.py 已内置零依赖 RFC 8032 Ed25519 公钥验签"},
        ]
        overall = "warn" if any(i["status"] == "warn" for i in items) else "ok"
        return {
            "simulated": True,
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": f"{sys.platform} (dev-simulator)",
            "overall": overall,
            "items": items,
        }

    def _ensure_sim_factory_backup_locked(self) -> str:
        bak_bin = self.edid_dir / "factory_backup.bin"
        bak_meta = self.edid_dir / "factory_backup.json"
        if bak_bin.is_file() and bak_meta.is_file():
            return hashlib.sha256(bak_bin.read_bytes()).hexdigest()
        raw_def = build_safe_cloned_edid(
            build_synthetic_sample_monitor_edid("RKP", 0x3588, "RK3588 HDMIRX", "DEFAULT"),
            "1080p60",
            2,
        )[0]
        sha = hashlib.sha256(raw_def).hexdigest()
        _write_bytes_atomic(bak_bin, raw_def)
        _write_json_atomic(bak_meta, {
            "sha256": sha,
            "byte_length": len(raw_def),
            "block_count": len(raw_def) // 128,
            "captured_from_node": "/dev/video0 (模拟)",
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "parsed": parse_edid(raw_def),
        })
        return sha

    def get_edid_status(self) -> dict[str, Any]:
        with self.lock:
            st = build_status_snapshot(self.edid_dir)
            req_fb = bool(self.cfg.get("system", {}).get("require_first_boot_edid", True))
            bound = bool(st.get("edid_provisioned", False))
            hist = st.get("historical_readback") or {}
            ab = st.get("active_binding")
            hist_matches_binding = bool(
                hist.get("verified")
                and ab is not None
                and str(hist.get("sha256", "")).lower() == str(ab.get("sha256", "")).lower()
                and int(hist.get("byte_length") or 0) == int(ab.get("byte_length") or 0)
            )
            paused = bool(st.get("auto_rebind_paused", False))
            live_ok = bool(self.vision_running and hist_matches_binding and not paused)
            cap_allowed = (not req_fb) or (bound and live_ok)
            if not req_fb:
                gate_state = "disabled"
            elif paused:
                gate_state = "restored_waiting_manual_rebind"
            elif cap_allowed:
                gate_state = "provisioned"
            else:
                gate_state = "waiting_hdmi_out_monitor"
            # 开发机模拟兼容字段：保留严格分离的 candidate/active_binding/runtime_readback，不把候选摘要写入 runtime_readback
            if ab is None and st.get("candidate"):
                cand = st["candidate"]
                st["report"] = cand.get("report")
                st["byte_exact_match"] = bool(cand.get("byte_exact_match", False))
            st["edid_bound_on_disk"] = bound
            st["edid_verified_this_boot"] = bool(bound and live_ok)
            st["edid_auto_rebind_paused"] = paused
            st["capture_allowed"] = cap_allowed
            st["edid_gate_state"] = gate_state
            st["edid_active_rev_id"] = (ab or {}).get("revision_id", "")
            st["edid_readback_sha256"] = str(hist.get("sha256", "")) if live_ok else ""
            st["edid_readback_bytes"] = int(hist.get("byte_length") or 0) if live_ok else 0
            st["edid_readback_node"] = str(hist.get("node", "")) if live_ok else ""
            st["edid_busy"] = False
            st["vision_online"] = self.vision_running
            st["vision_instance_id"] = "sim-vision-dev"
            st["runtime_readback"] = {
                "verified": live_ok,
                "disk_only": False,
                "vision_online": self.vision_running,
                "vision_instance_id": "sim-vision-dev" if self.vision_running else "",
                "state": "verified_live" if live_ok else ("vision_offline" if not self.vision_running else "unverified_this_boot"),
                "revision_id": (ab or {}).get("revision_id", "") if live_ok else "",
                "sha256": str(hist.get("sha256", "")) if live_ok else "",
                "byte_length": int(hist.get("byte_length") or 0) if live_ok else 0,
                "node": str(hist.get("node", "")) if live_ok else "",
            }
            st["readback_verified"] = live_ok
            st["applied_to_hdmirx"] = live_ok
            st["tools"] = {"python3_present": True, "v4l2_ctl_present": True}
            st["hdmi_outputs"] = [
                {
                    "connector": "card0-HDMI-A-1",
                    "status": "connected",
                    "edid_present": True,
                    "edid_bytes": 256,
                    "monitor_name": "AOC Q27G3XMN (模拟样本)",
                    "manufacturer_id": "AOC",
                    "product_code_hex": "0x2702",
                }
            ]
            st["hdmirx_node"] = "/dev/video0 (模拟)"
            st["max_driver_blocks"] = 2
            st["driver_capacity_reported"] = False
            st["v4l2_ctl_available"] = True
            st["write_enabled"] = bool(self.cfg.get("system", {}).get("edid_write_enabled", False))
            st["require_first_boot_edid"] = req_fb
            st["source_pc_verified"] = False
            st["simulated"] = True
            return st

    def provision_first_boot_edid(self, connector: str = "") -> Tuple[int, dict[str, Any]]:
        """开发机模拟首绑演示：写入不可变版本与模拟回读（明确标记 simulated=True，真实首绑需板端真实 HDMI OUT）。"""
        raw = build_synthetic_sample_monitor_edid()
        cloned_bytes, report = build_exact_cloned_edid(raw)
        sha = hashlib.sha256(cloned_bytes).hexdigest()
        with self.lock:
            store_info = classify_edid_store(self.edid_dir)
            fb_sha = self._ensure_sim_factory_backup_locked()
            next_gen = int(store_info["commit_generation"]) + 1
            conn_name = connector or "card0-HDMI-A-1"
            origin = f"drm:{conn_name}"
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            binding = _save_immutable_revision(
                state_dir=self.edid_dir,
                raw_bytes=cloned_bytes,
                source_raw_bytes=raw,
                mode="exact",
                source_kind="real_hdmi_out",
                source_origin=origin,
                report=report,
                node="/dev/video0 (模拟)",
                readback_sha=sha,
                first_boot_bound=True,
                commit_generation=next_gen,
                factory_backup_sha256=fb_sha,
                rflags_update={
                    "last_runtime_readback_verified": True,
                    "last_runtime_readback_sha256": sha,
                    "last_runtime_readback_bytes": len(cloned_bytes),
                    "last_runtime_readback_node": "/dev/video0 (模拟)",
                    "last_runtime_readback_at": now_iso,
                    "last_error": "",
                },
            )
            rflags = load_runtime_flags(self.edid_dir)
            rflags["last_runtime_readback_rev_id"] = binding["revision_id"]
            save_runtime_flags(self.edid_dir, rflags)
            self.add_log("info", "edid", f"模拟完成首次显示器 1:1 EDID 绑定（{binding['revision_id']}，非实板验证）")
        return 200, {
            "ok": True,
            "gate_state": "provisioned",
            "readback_verified": True,
            "hardware_verified_active": True,
            "first_boot_bound": True,
            "active_rev_id": binding["revision_id"],
            "readback_sha256": sha,
            "simulated": True,
            "state": self.get_edid_status(),
        }

    def capture_edid(self, mode: str = "exact", profile: str = "1080p60", blocks: int = 2, connector: str = "") -> Tuple[int, dict[str, Any]]:
        if mode not in ("exact", "safe_clamp"):
            return 400, {"ok": False, "error": "mode 仅支持 exact（1:1逐字节一致）或 safe_clamp（兼容裁剪）"}
        if mode == "safe_clamp" and profile not in ("1080p60", "1080p120"):
            return 400, {"ok": False, "error": "profile 仅支持 1080p60 或 1080p120"}
        if mode == "safe_clamp" and blocks not in (1, 2):
            return 400, {"ok": False, "error": "兼容裁剪仅支持 1 或 2 块"}
        raw = build_synthetic_sample_monitor_edid()
        if mode == "exact":
            cloned_bytes, report = build_exact_cloned_edid(raw)
        else:
            cloned_bytes, report = build_safe_cloned_edid(raw, profile=profile, blocks=blocks)
        with self.lock:
            store_info = classify_edid_store(self.edid_dir)
            cand_root = self.edid_dir / "candidates"
            cand_root.mkdir(parents=True, exist_ok=True)
            cand_sha = hashlib.sha256(cloned_bytes).hexdigest()
            cand_id = f"cand_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{secrets.token_hex(3)}_{cand_sha[:8]}"
            ver_dir = cand_root / cand_id
            ver_dir.mkdir(parents=True, exist_ok=True)
            conn_name = connector or "card0-HDMI-A-1"
            cand_meta = {
                "schema_version": "3.0",
                "candidate_id": cand_id,
                "created_commit_generation": int(store_info["commit_generation"]),
                "created_at_state": str(store_info["store_state"]),
                "source_kind": "simulated_preview",
                "source_origin": f"simulated:{conn_name} (AOC Q27G3XMN)",
                "connector": conn_name,
                "clone_mode": mode,
                "profile": profile if mode == "safe_clamp" else "exact_passthrough",
                "blocks": blocks if mode == "safe_clamp" else (len(cloned_bytes) // 128),
                "byte_exact_match": bool(report.get("byte_exact_match", False)),
                "deviated_from_exact": bool(report.get("deviated_from_exact", mode != "exact")),
                "sha256": cand_sha,
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                "byte_length": len(cloned_bytes),
                "source_byte_length": len(raw),
                "block_count": len(cloned_bytes) // 128,
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "report": report,
            }
            _write_bytes_atomic(ver_dir / "source_raw.bin", raw)
            _write_bytes_atomic(ver_dir / "candidate.bin", cloned_bytes)
            _write_json_atomic(ver_dir / "meta.json", cand_meta)
            _write_json_atomic(cand_root / "latest_candidate.json", {"candidate_id": cand_id, "sha256": cand_sha, "captured_at": cand_meta["captured_at"]})
            _write_bytes_atomic(cand_root / "source_raw.bin", raw)
            _write_bytes_atomic(cand_root / "candidate.bin", cloned_bytes)
            _write_json_atomic(cand_root / "candidate_meta.json", cand_meta)
            self.add_log("info", "edid", f"已只读采集候选 EDID（{report['cloned']['monitor_name']}，id={cand_id}，mode={mode}，未修改已确认绑定）")
        return 200, {"ok": True, "simulated": True, "candidate_id": cand_id, "candidate": cand_meta, "state": self.get_edid_status()}

    def apply_edid(self, candidate_id: str = "", expected_sha256: str = "") -> Tuple[int, dict[str, Any]]:
        with self.lock:
            if not bool(self.cfg.get("system", {}).get("edid_write_enabled", False)):
                return 403, {"ok": False, "error": "system.edid_write_enabled 当前为关闭状态，已拒绝写入 HDMI IN EDID"}
            cand_root = self.edid_dir / "candidates"
            if candidate_id:
                cdir = cand_root / candidate_id
                meta_p = cdir / "meta.json"
            else:
                cdir = cand_root
                meta_p = cand_root / "candidate_meta.json"
            cand_bin = cdir / "candidate.bin"
            cand_src = cdir / "source_raw.bin"
            if not cand_bin.is_file() or not meta_p.is_file():
                return 400, {"ok": False, "error": "尚未采集指定候选 EDID，请先从 HDMI OUT 只读采集"}
            cand_bytes = cand_bin.read_bytes()
            src_bytes = cand_src.read_bytes() if cand_src.is_file() else cand_bytes
            cand_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            sha = hashlib.sha256(cand_bytes).hexdigest()
            if expected_sha256 and expected_sha256.strip().lower() != sha:
                return 409, {"ok": False, "error": "候选摘要与当前版本不一致，已拒绝写入"}
            store_info = classify_edid_store(self.edid_dir)
            if "created_commit_generation" in cand_meta and int(cand_meta["created_commit_generation"]) != int(store_info["commit_generation"]):
                return 409, {"ok": False, "error": "该候选已过期（期间发生绑定变更或原厂恢复），请重新采集"}
            fb_sha = self._ensure_sim_factory_backup_locked()
            next_gen = int(store_info["commit_generation"]) + 1
            mode = str(cand_meta.get("clone_mode", "safe_clamp"))
            qualifies = bool(mode == "exact" and cand_bytes == src_bytes)
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            binding = _save_immutable_revision(
                state_dir=self.edid_dir,
                raw_bytes=cand_bytes,
                source_raw_bytes=src_bytes,
                mode=mode,
                source_kind=str(cand_meta.get("source_kind", "simulated_preview")),
                source_origin=str(cand_meta.get("source_origin", "simulated")),
                report=cand_meta.get("report") or {},
                node="/dev/video0 (模拟)",
                readback_sha=sha,
                first_boot_bound=qualifies,
                commit_generation=next_gen,
                factory_backup_sha256=fb_sha,
                rflags_update={
                    "last_runtime_readback_verified": True,
                    "last_runtime_readback_sha256": sha,
                    "last_runtime_readback_bytes": len(cand_bytes),
                    "last_runtime_readback_node": "/dev/video0 (模拟)",
                    "last_runtime_readback_at": now_iso,
                    "last_error": "",
                },
            )
            rflags = load_runtime_flags(self.edid_dir)
            rflags["last_runtime_readback_rev_id"] = binding["revision_id"]
            save_runtime_flags(self.edid_dir, rflags)
            self.add_log("warn", "edid", f"模拟写入候选 EDID ({binding['revision_id']}，mode={mode}，真实写入与回读需实板核验)")
        return 200, {"ok": True, "simulated": True, "readback_verified": True, "active_rev_id": binding["revision_id"], "readback_sha256": sha, "state": self.get_edid_status()}

    def restore_edid(self) -> Tuple[int, dict[str, Any]]:
        with self.lock:
            store_info = classify_edid_store(self.edid_dir)
            bak_status, _, bak_bytes, bak_err = validate_factory_backup(self.edid_dir, store_info)
            if bak_status != "valid" or bak_bytes is None:
                return 400, {"ok": False, "error": bak_err or "尚无有效的原厂默认 EDID 备份，无法恢复"}
            got_sha = hashlib.sha256(bak_bytes).hexdigest()
            next_gen = int(store_info["commit_generation"]) + 1
            _commit_binding_state(
                state_dir=self.edid_dir,
                state_name="restored_paused",
                commit_generation=next_gen,
                auto_rebind_paused=True,
                active_binding=None,
                factory_backup_sha256=got_sha,
                rflags_update={
                    "last_runtime_readback_verified": False,
                    "last_runtime_readback_sha256": got_sha,
                    "last_runtime_readback_bytes": len(bak_bytes),
                    "last_runtime_readback_node": "/dev/video0 (模拟)",
                    "last_runtime_readback_rev_id": "",
                    "last_runtime_readback_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "last_error": "",
                },
            )
            self.add_log("info", "edid", "已模拟恢复 HDMI IN 原厂默认 EDID 并暂停自动重绑")
        return 200, {"ok": True, "simulated": True, "restored_to_factory": True, "readback_verified": True, "readback_sha256": got_sha, "auto_rebind_paused": True, "message": "已恢复 HDMI IN 原厂默认 EDID 并暂停自动重绑（模拟）", "state": self.get_edid_status()}

    def request_reboot(self, action: str, confirm: str) -> Tuple[int, dict[str, Any]]:
        if action != "reboot" or confirm != "REBOOT":
            return 400, {"error": "需要显式确认参数 action=reboot 且 confirm=REBOOT"}
        with self.lock:
            self.add_log("warn", "system", "收到模拟软重启确认指令（开发机不执行宿主机重启）")
        return 202, {
            "ok": True,
            "simulated": True,
            "message": "模拟软重启指令已校验通过（真实香橙派 5 Plus 上将在 1 秒后安全重启并恢复当前控制台地址）",
        }


def make_handler(state: SimState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # 避免向标准错误打印令牌或高频日志

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

        def _send_json(self, status: int, payload: Any, extra_headers: Optional[List[Tuple[str, str]]] = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self, *, loopout: bool = False) -> Tuple[Optional[dict[str, Any]], Optional[str]]:
            def single_switch(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                if len(pairs) != 1 or pairs[0][0] != "enabled" or not isinstance(pairs[0][1], bool):
                    raise ValueError("请求体只能包含布尔字段 enabled")
                return dict(pairs)

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > (1024 if loopout else 2 * 1024 * 1024):
                    return None, "请求体为空或过大"
                raw = self.rfile.read(length)
                obj = json.loads(raw.decode("utf-8"), object_pairs_hook=single_switch if loopout else None)
                if not isinstance(obj, dict):
                    return None, "JSON 根节点必须是对象"
                return obj, None
            except Exception as exc:
                return None, f"JSON 解析失败: {exc}"

        def _extract_token(self) -> Optional[str]:
            auth = self.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                return auth[7:].strip()
            cookie_hdr = self.headers.get("Cookie", "")
            if cookie_hdr:
                c = cookies.SimpleCookie()
                c.load(cookie_hdr)
                if "aiyolo_session" in c:
                    return c["aiyolo_session"].value
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if "token" in qs and parsed.path == "/api/v1/preview.mjpg":
                return qs["token"][0]
            return None

        def _require_auth(self, is_write: bool = False) -> bool:
            need = state.require_auth or (is_write and state.protect_writes)
            if not need:
                return True
            if state.cred_hash is None:
                self._send_json(401, {"error": "admin_setup_required", "message": "管理操作受保护，请先初始化管理员密码后登录"})
                return False
            if not state.valid_token(self._extract_token()):
                self._send_json(401, {"error": "unauthorized", "message": "此管理操作需要管理员登录认证"})
                return False
            return True

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            p = parsed.path

            if p == "/api/v1/auth/status":
                self._send_json(
                    200,
                    {
                        "initialized": state.cred_hash is not None,
                        "auth_required": state.require_auth,
                        "protect_writes": state.protect_writes,
                        "authenticated": state.valid_token(self._extract_token()),
                        "simulated": True,
                    },
                )
                return

            if p == "/api/v1/status":
                if not self._require_auth():
                    return
                with state.lock:
                    cfg = state.cfg
                    active_m = state._resolve_confirmed_active_model_locked()
                    edid_cur = build_status_snapshot(state.edid_dir)
                    edid_bound = bool(edid_cur.get("edid_provisioned", False))
                    edid_rb = bool(edid_cur.get("readback_verified", False))
                    edid_paused = bool(edid_cur.get("auto_rebind_paused", False))
                    req_fb = bool(cfg.get("system", {}).get("require_first_boot_edid", True))
                    cap_ok = (not req_fb) or (edid_bound and edid_rb)
                    if not req_fb:
                        edid_gate = "disabled"
                    elif edid_paused:
                        edid_gate = "restored_waiting_manual_rebind"
                    elif cap_ok:
                        edid_gate = "provisioned"
                    else:
                        edid_gate = "waiting_hdmi_out_monitor"
                    edid_gated_now = state.enforce_first_boot_edid and req_fb and not cap_ok
                    want_workers = (
                        int(cfg.get("vision", {}).get("worker_threads", 1))
                        if cfg.get("vision", {}).get("inference_mode") == "multi_core"
                        else 1
                    )
                    single_mask = str(cfg.get("vision", {}).get("npu_core_mask", "core0"))
                    want_mask = ",".join(f"core{i}" for i in range(want_workers)) if want_workers > 1 else single_mask
                    want_bufs = max(int(cfg.get("vision", {}).get("buffer_count", 4)), want_workers + 2)
                    self._send_json(200, {
                        "data_source": "simulated_dev_server",
                        "simulated": True,
                        "banner": "开发机模拟模式：以下状态为离线占位/合成数据，非香橙派实板实测",
                        "uptime_sec": int(time.monotonic() - state.start_time),
                        "config_version": cfg["config_version"],
                        "network_guard": state.network_status_locked(),
                        "capabilities": {
                            "mjpeg_preview": True,
                            "mjpeg_preview_reason": "",
                            "static_test_image_inference": True,
                            "static_test_image_reason": "开发机模拟预览（板端单图 RKNN 推理通道尚未接入）",
                            "debug_capture": True,
                            "debug_capture_reason": "开发机模拟抓拍（板端实时双图抓拍通道尚未接入）",
                        },
                        "vision": {
                            "running": state.vision_running and not edid_gated_now,
                            "hdmi_loopout": {
                                "enabled": cfg["vision"]["hdmi_loopout"],
                                "supported": False,
                                "state": "unsupported" if cfg["vision"]["hdmi_loopout"] else "off",
                                "connector": "", "mode": "", "path": "", "fps": 0,
                                "displayed_frames": 0, "dropped_frames": 0,
                                "last_error": "开发机模拟模式，不输出 HDMI 画面" if cfg["vision"]["hdmi_loopout"] else "",
                            },
                            "vision_instance_id": state.vision_instance_id,
                            "signal_locked": state.hdmi_locked and not edid_gated_now,
                            "detection_enabled": bool(cfg.get("detection", {}).get("enabled", True)),
                            "edid_provisioned": cap_ok if req_fb else True,
                            "edid_bound_on_disk": edid_bound,
                            "edid_verified_this_boot": bool(edid_bound and edid_rb),
                            "edid_auto_rebind_paused": edid_paused,
                            "capture_allowed": (not edid_gated_now) if state.enforce_first_boot_edid else cap_ok,
                            "edid_gate_state": edid_gate,
                            "edid_active_rev_id": (edid_cur.get("active_binding") or {}).get("revision_id", ""),
                            "edid_readback_sha256": (edid_cur.get("runtime_readback") or {}).get("sha256", ""),
                            "signal_generation": state.signal_gen,
                            "input_timing": "1920x1080 @ 60.00 Hz (模拟)" if state.hdmi_locked else "未锁定",
                            "pixel_format": "NV12 (模拟)",
                            "capture_fps": 0.0,
                            "infer_fps": 0.0,
                            "preview_fps": 0.0,
                            "driver_dropped_frames": 0,
                            "infer_skipped_frames": 0,
                            "preview_dropped_frames": 0,
                            "board_latency_p95_ms": None,
                            "e2e_latency_p95_ms": None,
                            "preprocess_path": "simulated",
                            "inference_mode": cfg.get("vision", {}).get("inference_mode", "single_core"),
                            "worker_threads": want_workers,
                            "desired_worker_threads": want_workers,
                            "actual_worker_threads": want_workers,
                            "npu_core_mask": single_mask,
                            "desired_npu_core_mask": want_mask,
                            "actual_npu_core_mask": want_mask,
                            "core_mask_applied": False,
                            "desired_buffer_count": want_bufs,
                            "actual_buffer_count": want_bufs,
                            "out_of_order_policy": cfg.get("vision", {}).get("out_of_order_policy", "drop_stale"),
                            "active_model_id": cfg["detection"]["active_model_id"],
                            "active_model_sha256": str(active_m.get("sha256", "")).lower() if active_m else str(cfg["detection"].get("active_model_sha256", "")),
                            "active_model_manifest_sha256": str(active_m.get("manifest_sha256", "")).lower() if active_m else str(cfg["detection"].get("active_model_manifest_sha256", "")),
                            "switch_in_progress": False,
                            "last_switch_outcome": "idle",
                            "model_loaded": active_m is not None,
                            "model_input_width": int(active_m["input"]["width"]) if active_m else 640,
                            "model_input_height": int(active_m["input"]["height"]) if active_m else 640,
                            "last_error": "无（模拟模式）",
                        },
                        "mtkmbox": {
                            "running": state.mtkmbox_running,
                            "enabled": bool(cfg.get("mtkmbox", {}).get("enabled", True)),
                            "connected": False,
                            "handshake_ok": False,
                            "port_path": cfg.get("mtkmbox", {}).get("port_path", ""),
                            "baud_rate": cfg.get("mtkmbox", {}).get("baud_rate", 115200),
                            "protocol": cfg.get("mtkmbox", {}).get("protocol", "makcu_ascii"),
                            "detected_protocol": "模拟模式（未接真实 CH343）",
                            "buttons": state.mtkmbox_buttons.as_dict(),
                            "last_trigger": state.mtkmbox_last_trigger,
                            "last_error": "无（可使用界面按键模拟触发）",
                        },
                        "mouse_bridge": {
                            "running": state.mouse_running,
                            "mode": "deprecated_by_mtkmbox",
                            "device_label": "已改用外接 mtkmbox（CH343 串口）",
                            "compat_status": "不再需要",
                            "udc_state": "已停用",
                            "last_error": "",
                        },
                        "resources": {
                            "cpu_pct": None,
                            "mem_used_mb": None,
                            "mem_total_mb": None,
                            "soc_temp_c": None,
                            "npu_temp_c": None,
                            "disk_used_gb": None,
                            "disk_total_gb": None,
                            "lan_ip": "127.0.0.1 (开发机模拟)",
                        },
                    })
                return

            if p == "/api/v1/detections/latest":
                if not self._require_auth():
                    return
                self._send_json(200, state.current_detection_frame())
                return

            if p == "/api/v1/mtkmbox/buttons/stream":
                if not self._require_auth():
                    return
                token = self._extract_token()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                previous = None
                heartbeat = 0.0
                try:
                    while True:
                        now = time.monotonic()
                        if now >= heartbeat and state.require_auth and not state.valid_token(token):
                            return
                        with state.lock:
                            enabled = state.mtkmbox_running and state.cfg.get("mtkmbox", {}).get("enabled", True)
                            mask = sum(1 << i for i, key in enumerate(state.button_presses)
                                       if getattr(state.mtkmbox_buttons, key))
                            snap = {"connected": bool(enabled), "mask": mask if enabled else 0,
                                    "presses": list(state.button_presses.values())}
                        if snap != previous or now >= heartbeat:
                            self.wfile.write(("data: " + json.dumps(snap) + "\n\n").encode("utf-8"))
                            self.wfile.flush()
                            previous = snap
                            heartbeat = now + 1
                        time.sleep(0.02)
                except OSError:
                    pass
                return

            if p == "/api/v1/detections/stream":
                if not self._require_auth():
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    for _ in range(3600):
                        frame = state.current_detection_frame()
                        payload = json.dumps(frame, ensure_ascii=False)
                        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.25)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            if p == "/api/v1/network/status":
                if not self._require_auth():
                    return
                with state.lock:
                    self._send_json(200, state.network_status_locked())
                return

            if p == "/api/v1/network/wifi/status":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_wifi_status())
                return

            if p == "/api/v1/config":
                if not self._require_auth():
                    return
                with state.lock:
                    self._send_json(200, state.cfg)
                return

            if p == "/api/v1/models":
                if not self._require_auth():
                    return
                with state.lock:
                    act_id = str(state.cfg["detection"].get("active_model_id", ""))
                    active_m = state._resolve_confirmed_active_model_locked()
                    act_sha = str(active_m.get("sha256", "")).lower() if active_m else str(state.cfg["detection"].get("active_model_sha256", "")).lower()
                    act_msha = str(active_m.get("manifest_sha256", "")).lower() if active_m else str(state.cfg["detection"].get("active_model_manifest_sha256", "")).lower()
                    listed = []
                    for m in state.models:
                        m_copy = copy.deepcopy(m)
                        m_copy["manifest_sha256"] = str(m_copy.get("manifest_sha256") or state._canonical_manifest_sha256(m_copy)).lower()
                        is_act = (
                            bool(act_id)
                            and m_copy.get("id") == act_id
                            and (not act_sha or str(m_copy.get("sha256", "")).lower() == act_sha)
                            and (not act_msha or m_copy["manifest_sha256"] == act_msha)
                        )
                        m_copy["is_active_version"] = is_act
                        listed.append(m_copy)
                    self._send_json(
                        200,
                        {
                            "simulated": True,
                            "models": listed,
                            "active_model": copy.deepcopy(active_m) if active_m else None,
                            "runtime_model": {
                                "vision_online": True,
                                "model_loaded": active_m is not None,
                                "active_model_id": act_id,
                                "active_model_sha256": act_sha,
                                "active_model_manifest_sha256": act_msha,
                                "input_width": int(active_m["input"]["width"]) if active_m else 0,
                                "input_height": int(active_m["input"]["height"]) if active_m else 0,
                                "matches_confirmed": active_m is not None,
                            },
                            "active_model_id": act_id,
                            "active_model_sha256": act_sha,
                            "active_model_manifest_sha256": act_msha,
                        },
                    )
                return

            if p == "/api/v1/models/jobs":
                if not self._require_auth():
                    return
                self._send_json(200, state.list_convert_jobs())
                return

            if p == "/api/v1/hardware/diagnostics":
                if not self._require_auth():
                    return
                edid_st = state.get_edid_status()
                self._send_json(200, {
                    "simulated": True,
                    "hdmi": {
                        "state": "模拟信号（未连接实板）",
                        "node": "按能力动态发现（不固定 /dev/video0）",
                        "timing": "待上板读取",
                        "edid_backup_available": bool(edid_st.get("has_default_backup", False)),
                        "edid_write_supported_v1": bool(state.cfg.get("system", {}).get("edid_write_enabled", False)),
                    },
                    "mtkmbox": {
                        "port_path": state.cfg.get("mtkmbox", {}).get("port_path", ""),
                        "baud_rate": state.cfg.get("mtkmbox", {}).get("baud_rate", 115200),
                        "protocol": state.cfg.get("mtkmbox", {}).get("protocol", "makcu_ascii"),
                        "ch343_ports": discover_ch343_ports(),
                        "note": "已核对 8K/1K 协议：默认 MAKCU ASCII 115200 8N1；推荐 km.echo(0) + km.buttons(1) 10B 事件流（字节级解析，兼容 0x0A/0x0D 掩码）。",
                    },
                    "usb": {
                        "udc_state": "已停用（改用外接 mtkmbox CH343 串口）",
                        "f_hid_warning": "已按需求取消板载 USB OTG 鼠标兼容性适配，改为外接 mtkmbox 透传盒子。",
                        "matrix_rows": state.read_usb_matrix(),
                        "last_report": state.last_usb_compare,
                    },
                })
                return

            if p == "/api/v1/hardware/edid/status":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_edid_status())
                return

            if p == "/api/v1/logs":
                if not self._require_auth():
                    return
                with state.lock:
                    self._send_json(200, {"simulated": True, "entries": list(state.logs)})
                return

            if p == "/api/v1/ota/status":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_ota_status())
                return

            if p == "/api/v1/feedback":
                if not self._require_auth():
                    return
                self._send_json(200, state.list_feedback())
                return

            if p == "/api/v1/feedback/export-ai-safe":
                if not self._require_auth():
                    return
                self._send_json(200, state.export_feedback_ai_safe())
                return

            if p == "/api/v1/feedback/diagnostic-bundle":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_diagnostic_copy_bundle())
                return

            if p == "/api/v1/debug-capture/status":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_debug_capture_status())
                return

            if p == "/api/v1/debug-capture/frame":
                if not self._require_auth():
                    return
                qs = parse_qs(parsed.query)
                sid = (qs.get("session_id") or [""])[0]
                fname = (qs.get("file") or [""])[0]
                fpath = validate_session_and_frame_path(state.debug_cap_dir, sid, fname)
                if fpath is None:
                    self._send_json(400, {"error": "非法会话/帧文件名或图像不存在"})
                    return
                raw = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            if p == "/api/v1/debug-capture/download":
                if not self._require_auth():
                    return
                qs = parse_qs(parsed.query)
                sid = (qs.get("session_id") or [""])[0]
                zpath = validate_session_zip_path(state.debug_cap_dir, sid)
                if zpath is None:
                    self._send_json(400, {"error": "非法会话 ID 或压缩包不存在"})
                    return
                raw = zpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="aiyolo-debug-{sid}.zip"')
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            if p == "/api/v1/preview.mjpg":
                if not self._require_auth():
                    return
                if not HAS_PILLOW:
                    self._send_json(503, {"error": "Pillow 未安装，无法生成模拟 MJPEG 预览"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=aiyoloframe")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with state.lock:
                    state.preview_viewers += 1
                try:
                    for _ in range(3600):
                        max_fps = max(1, min(15, int(state.cfg["preview"]["max_fps"])))
                        frame = state.current_detection_frame()
                        jpeg = state.render_preview_jpeg(frame)
                        part = (
                            b"--aiyoloframe\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            + jpeg
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                        time.sleep(1.0 / max_fps)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with state.lock:
                        state.preview_viewers = max(0, state.preview_viewers - 1)
                return

            if p == "/api/v1/system/selfcheck":
                if not self._require_auth():
                    return
                self._send_json(200, state.run_selfcheck())
                return

            if p.startswith("/api/"):
                self._send_json(404, {"error": "not found"})
                return

            # 托管离线构建后的 Vue 3 dist 静态资源
            if os.path.isdir(state.static_dir):
                rel = p.lstrip("/") or "index.html"
                full = os.path.normpath(os.path.join(state.static_dir, rel))
                if not full.startswith(os.path.normpath(state.static_dir)):
                    self._send_json(403, {"error": "forbidden"})
                    return
                if not os.path.isfile(full):
                    full = os.path.join(state.static_dir, "index.html")
                if os.path.isfile(full):
                    ext = os.path.splitext(full)[1].lower()
                    ctype = {
                        ".html": "text/html; charset=utf-8",
                        ".js": "application/javascript; charset=utf-8",
                        ".css": "text/css; charset=utf-8",
                        ".svg": "image/svg+xml",
                        ".png": "image/png",
                        ".json": "application/json; charset=utf-8",
                        ".woff2": "font/woff2",
                    }.get(ext, "application/octet-stream")
                    with open(full, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

            self._send_json(200, {"service": "aiyolo-dev-simulator", "simulated": True, "hint": "前端未构建，请先在 web/ 下执行 npm run build"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            p = parsed.path

            if p == "/api/v1/auth/setup":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                ok, msg = state.setup_password(str(body.get("password", "")))
                if not ok:
                    self._send_json(400, {"error": msg})
                    return
                self._send_json(200, {"ok": True})
                return

            if p == "/api/v1/auth/login":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                tok = state.login(str(body.get("password", "")))
                if not tok:
                    self._send_json(401, {"error": "密码错误或尚未初始化"})
                    return
                cookie_val = f"aiyolo_session={tok}; HttpOnly; Path=/; SameSite=Strict"
                self._send_json(200, {"token": tok}, extra_headers=[("Set-Cookie", cookie_val)])
                return

            if p == "/api/v1/auth/logout":
                if not self._require_auth():
                    return
                tok = self._extract_token()
                if tok:
                    with state.lock:
                        state.sessions.pop(tok, None)
                self._send_json(200, {"ok": True}, extra_headers=[("Set-Cookie", "aiyolo_session=; HttpOnly; Path=/; Max-Age=0")])
                return

            if not self._require_auth(is_write=True):
                return

            if p == "/api/v1/services/vision":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                action = body.get("action")
                with state.lock:
                    if action == "start":
                        state.vision_running = True
                    elif action == "stop":
                        state.vision_running = False
                    elif action == "restart":
                        state.vision_running = True
                        state.signal_gen += 1
                    else:
                        self._send_json(400, {"error": "action 必须为 start|stop|restart"})
                        return
                    state.add_log("info", "vision", f"模拟视觉服务动作: {action}（不影响独立鼠标桥接）")
                    self._send_json(200, {"ok": True, "vision_running": state.vision_running, "mouse_running": state.mouse_running, "simulated": True})
                return

            if p == "/api/v1/services/mtkmbox":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                action = body.get("action")
                with state.lock:
                    if action == "start":
                        state.mtkmbox_running = True
                    elif action == "stop":
                        state.mtkmbox_running = False
                    else:
                        self._send_json(400, {"error": "action 必须为 start|stop"})
                        return
                    state.add_log("info", "mtkmbox", f"模拟 mtkmbox 串口监听服务动作: {action}")
                    self._send_json(200, {"ok": True, "mtkmbox_running": state.mtkmbox_running, "simulated": True})
                return

            if p == "/api/v1/sim/mtkmbox-button":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                try:
                    res = state.simulate_mtkmbox_button(str(body.get("button", "")), bool(body.get("pressed", False)))
                    self._send_json(200, {"ok": True, "simulated": True, **res})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if p == "/api/v1/services/mouse":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                action = body.get("action")
                with state.lock:
                    if action == "start":
                        state.mouse_running = True
                    elif action == "stop":
                        state.mouse_running = False
                    else:
                        self._send_json(400, {"error": "action 必须为 start|stop"})
                        return
                    state.add_log("info", "mouse-bridge", f"模拟鼠标桥接服务动作: {action}（独立于视觉服务）")
                    self._send_json(200, {"ok": True, "mouse_running": state.mouse_running, "simulated": True})
                return

            if p == "/api/v1/models/calibration-upload":
                qs = parse_qs(parsed.query)
                label = (qs.get("label") or [""])[0]
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "无效的 Content-Length"})
                    return
                if length <= 0 or length > 64 * 1024 * 1024:
                    self._send_json(400, {"error": "校准压缩包为空或超过 64MB 上限"})
                    return
                code, resp = state.upload_calibration_zip(label, self.rfile.read(length))
                self._send_json(code, resp)
                return

            if p == "/api/v1/models/test-image":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "无效的 Content-Length"})
                    return
                if length <= 0 or length > 16 * 1024 * 1024:
                    self._send_json(400, {"error": "测试图片为空或超过 16MB 上限"})
                    return
                code, resp = state.run_static_test_image(self.rfile.read(length))
                self._send_json(code, resp)
                return

            if p == "/api/v1/system/power":
                body, err = self._read_json()
                if err or body is None:
                    self._send_json(400, {"error": err or "请求体无效"})
                    return
                code, resp = state.request_reboot(str(body.get("action", "")), str(body.get("confirm", "")))
                self._send_json(code, resp)
                return

            if p == "/api/v1/models/convert-upload":
                qs = parse_qs(parsed.query)
                params = {k: v[0] for k, v in qs.items() if v}
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json(400, {"error": "无效的 Content-Length"})
                    return
                if length <= 0 or length > 128 * 1024 * 1024:
                    self._send_json(400, {"error": "上传文件为空或超过开发机模拟上限 (128MB)"})
                    return
                payload = self.rfile.read(length)
                code, resp = state.submit_convert_upload(params, payload)
                self._send_json(code, resp)
                return

            if p == "/api/v1/models/validate":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                ok, errs = validate_manifest(body)
                if ok:
                    with state.lock:
                        existing = [m for m in state.models if m["id"] != body["id"]]
                        entry = {**body, "valid": True, "errors": [], "simulated_weights": True, "trial_status": "清单校验通过（候选区，待试跑切换）"}
                        entry["manifest_sha256"] = state._canonical_manifest_sha256(entry)
                        existing.append(entry)
                        state.models = existing
                        state.add_log("info", "models", f"导入模型清单并校验通过: {body['id']}")
                self._send_json(200 if ok else 400, {"valid": ok, "errors": errs})
                return

            if p == "/api/v1/models/switch":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                mid = str(body.get("model_id", ""))
                want_sha = str(body.get("sha256", "") or "").strip().lower()
                want_msha = str(body.get("manifest_sha256", "") or "").strip().lower()
                with state.lock:
                    if bool(want_sha) != bool(want_msha):
                        self._send_json(400, {"ok": False, "status": "rejected", "error": "sha256 与 manifest_sha256 必须同时提供合法 64 位十六进制或同时省略"})
                        return
                    if want_sha and (len(want_sha) != 64 or len(want_msha) != 64):
                        self._send_json(400, {"ok": False, "status": "rejected", "error": "sha256 或 manifest_sha256 格式非法"})
                        return
                    target = next((m for m in state.models if m["id"] == mid and m.get("valid")), None)
                    if not target:
                        state.add_log("warn", "models", f"拒绝切换无效模型: {mid}，保持原模型")
                        self._send_json(400, {"error": "模型不存在或未通过校验，继续使用上一有效模型"})
                        return
                    m_sha = str(target.get("sha256") or "").lower()
                    m_msha = str(target.get("manifest_sha256") or state._canonical_manifest_sha256(target)).lower()
                    if want_sha and (want_sha != m_sha or want_msha != m_msha):
                        self._send_json(
                            409,
                            {
                                "ok": False,
                                "status": "version_conflict",
                                "active_model_id": state.cfg["detection"]["active_model_id"],
                                "error": f"候选模型版本已变化，请刷新模型列表后重新确认 (want={want_msha[:12]} cur={m_msha[:12]})",
                            },
                        )
                        return
                    target["manifest_sha256"] = m_msha
                    state.confirmed_active_model = copy.deepcopy(target)
                    state.cfg["detection"]["active_model_id"] = mid
                    if m_sha:
                        state.cfg["detection"]["active_model_sha256"] = m_sha
                    state.cfg["detection"]["active_model_manifest_sha256"] = m_msha
                    state.cfg["config_version"] += 1
                    state._write_atomic(state.cfg_path, state.cfg)
                    state.add_log("info", "models", f"模拟切换当前模型至 {mid}")
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "active_model_id": mid,
                            "active_model_sha256": m_sha,
                            "active_model_manifest_sha256": m_msha,
                            "config_version": state.cfg["config_version"],
                            "sha256": m_sha,
                            "simulated": True,
                        },
                    )
                return

            if p == "/api/v1/auth/change-password":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                ok, msg = state.change_password(str(body.get("old_password", "")), str(body.get("new_password", "")))
                if not ok:
                    self._send_json(400, {"error": msg})
                    return
                self._send_json(200, {"ok": True}, extra_headers=[("Set-Cookie", "aiyolo_session=; HttpOnly; Path=/; Max-Age=0")])
                return

            if p == "/api/v1/models/delete":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                mid = str(body.get("model_id", ""))
                if not is_valid_model_id(mid):
                    self._send_json(400, {"error": "非法模型 ID（已拦截路径穿越或保留目录名）"})
                    return
                with state.lock:
                    if mid == state.cfg["detection"]["active_model_id"]:
                        self._send_json(400, {"error": "不能删除当前正在使用的模型"})
                        return
                    before = len(state.models)
                    state.models = [m for m in state.models if m["id"] != mid]
                    if len(state.models) == before:
                        self._send_json(404, {"error": "模型不存在"})
                        return
                    state.add_log("info", "models", f"已移除模型清单: {mid}")
                self._send_json(200, {"ok": True})
                return

            if p == "/api/v1/network/apply":
                with state.lock:
                    timeout_sec = int(state.cfg["network"].get("rollback_timeout_sec", 60))
                self._send_json(200, state.begin_network_guard(timeout_sec))
                return

            if p == "/api/v1/network/confirm":
                body, _ = self._read_json()
                tx_id = str((body or {}).get("tx_id", "") or "")
                code, resp = state.confirm_network_guard(tx_id)
                self._send_json(code, resp)
                return

            if p == "/api/v1/network/wifi/scan":
                self._send_json(200, state.scan_wifi())
                return

            if p == "/api/v1/network/wifi/connect":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                code, resp = state.connect_wifi(
                    str(body.get("ssid", "")),
                    str(body.get("password", "")),
                    bool(body.get("hidden", False)),
                )
                self._send_json(code, resp)
                return

            if p == "/api/v1/network/wifi/forget":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                code, resp = state.forget_wifi(str(body.get("name", "")))
                self._send_json(code, resp)
                return

            if p == "/api/v1/tracker/lock":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                tid = int(body.get("track_id", -1))
                with state.lock:
                    if tid > 0:
                        state.tracker.lock_target(tid)
                        state.add_log("info", "tracker", f"已锁定跟踪目标 track_id=#{tid}")
                    else:
                        state.tracker.unlock()
                        state.add_log("info", "tracker", "已解除目标锁定")
                    self._send_json(200, {"ok": True, "locked_track_id": state.tracker.locked_id, "lock_state": state.tracker.lock_state})
                return

            if p == "/api/v1/sim/hdmi-lock":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                with state.lock:
                    state.hdmi_locked = bool(body.get("locked", True))
                    state.signal_gen += 1
                    state.add_log("info", "simulator", f"模拟 HDMI 信号{'锁定' if state.hdmi_locked else '断开'}，generation=#{state.signal_gen}")
                    self._send_json(200, {"ok": True, "hdmi_locked": state.hdmi_locked, "signal_generation": state.signal_gen})
                return

            if p == "/api/v1/hardware/edid/provision":
                body, _ = self._read_json()
                conn = str((body or {}).get("connector", "") or "")
                code, resp = state.provision_first_boot_edid(conn)
                self._send_json(code, resp)
                return

            if p == "/api/v1/hardware/edid/capture":
                body, _ = self._read_json()
                mode = str((body or {}).get("mode", "exact") or "exact")
                prof = str((body or {}).get("profile", "1080p60") or "1080p60")
                blks = int((body or {}).get("blocks", 2) or 2)
                conn = str((body or {}).get("connector", "") or "")
                code, resp = state.capture_edid(mode, prof, blks, conn)
                self._send_json(code, resp)
                return

            if p == "/api/v1/hardware/edid/apply":
                body, _ = self._read_json()
                cid = str((body or {}).get("candidate_id", "") or "")
                sha = str((body or {}).get("sha256", "") or "")
                code, resp = state.apply_edid(cid, sha)
                self._send_json(code, resp)
                return

            if p == "/api/v1/hardware/edid/restore":
                code, resp = state.restore_edid()
                self._send_json(code, resp)
                return

            if p == "/api/v1/hardware/usb-report":
                body, err = self._read_json()
                if err:
                    self._send_json(400, {"error": err})
                    return
                # 仅接受脱敏对照报告结构（丢弃潜在明文 serial）
                if "checks" not in body or "overall_status" not in body:
                    self._send_json(400, {"error": "报告格式无效：缺少 checks 或 overall_status"})
                    return
                body.pop("serial", None)
                with state.lock:
                    state.last_usb_compare = body
                    state.add_log("info", "hardware", f"已导入脱敏 USB 对照报告: {body.get('device_label', 'unknown')} -> {body.get('overall_status')}")
                self._send_json(200, {"ok": True, "report": body})
                return

            if p == "/api/v1/ota/check":
                body, _ = self._read_json()
                url = str((body or {}).get("manifest_url", ""))
                code, resp = state.check_ota_update(url)
                self._send_json(code, resp)
                return

            if p == "/api/v1/ota/apply":
                body, _ = self._read_json()
                url = str((body or {}).get("manifest_url", ""))
                code, resp = state.apply_ota_update(url)
                self._send_json(code, resp)
                return

            if p == "/api/v1/ota/rollback":
                body, _ = self._read_json()
                snap = str((body or {}).get("snapshot", ""))
                code, resp = state.rollback_ota_update(snap)
                self._send_json(code, resp)
                return

            if p == "/api/v1/feedback":
                body, err = self._read_json()
                if err or body is None:
                    self._send_json(400, {"error": err or "请求体无效"})
                    return
                code, resp = state.submit_feedback(body)
                self._send_json(code, resp)
                return

            if p == "/api/v1/debug-capture/start":
                body, _ = self._read_json()
                mode = str((body or {}).get("mode", "single"))
                dur = float((body or {}).get("duration_sec", 10.0) or 10.0)
                code, resp = state.start_debug_capture(mode, dur)
                self._send_json(code, resp)
                return

            if p == "/api/v1/debug-capture/stop":
                self._send_json(200, state.stop_debug_capture())
                return

            if p == "/api/v1/debug-capture/delete":
                body, err = self._read_json()
                if err or body is None:
                    self._send_json(400, {"error": err or "请求体无效"})
                    return
                code, resp = state.delete_debug_capture(str(body.get("session_id", "")))
                self._send_json(code, resp)
                return

            if p == "/api/v1/config/rollback":
                with state.lock:
                    if not os.path.isfile(state.cfg_bak_path):
                        self._send_json(400, {"error": "暂无可回滚的上一版本配置"})
                        return
                    with open(state.cfg_bak_path, "r", encoding="utf-8") as f:
                        prev = json.load(f)
                    if error := normalize_loopout(prev):
                        self._send_json(400, {"error": error})
                        return
                    # T07: 通用配置回滚必须保护已确认生效模型与强制首绑约束，不可悄悄关闭或清空生效模型
                    prev.setdefault("detection", {})["active_model_id"] = state.cfg.get("detection", {}).get("active_model_id", "")
                    if "active_model_sha256" in state.cfg.get("detection", {}):
                        prev["detection"]["active_model_sha256"] = state.cfg["detection"]["active_model_sha256"]
                    if "active_model_manifest_sha256" in state.cfg.get("detection", {}):
                        prev["detection"]["active_model_manifest_sha256"] = state.cfg["detection"]["active_model_manifest_sha256"]
                    if bool(state.cfg.get("system", {}).get("require_first_boot_edid", True)):
                        prev.setdefault("system", {})["require_first_boot_edid"] = True
                    prev["config_version"] = state.cfg["config_version"] + 1
                    prev["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    state._write_atomic(state.cfg_path, prev)
                    state.cfg = prev
                    state._sync_mtkmbox_rules_locked()
                    state.add_log("info", "config", f"已回滚配置至上一备份并生成 v{prev['config_version']}（已保留生效模型与首绑约束）")
                    self._send_json(200, prev)
                return

            self._send_json(404, {"error": "not found"})

        def do_PUT(self) -> None:
            parsed = urlparse(self.path)
            loopout = parsed.path == "/api/v1/hardware/hdmi/loopout"
            if not loopout and parsed.path != "/api/v1/config":
                self._send_json(404, {"error": "not found"})
                return
            if not self._require_auth(is_write=True):
                return
            body, err = self._read_json(loopout=loopout)
            if err or body is None:
                self._send_json(400, {"error": err or "请求体无效"})
                return
            if loopout:
                with state.lock:
                    saved = copy.deepcopy(state.cfg)
                    saved["vision"]["hdmi_loopout"] = body["enabled"]
                    saved["config_version"] += 1
                    saved["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    state._write_atomic(state.cfg_bak_path, state.cfg)
                    state._write_atomic(state.cfg_path, saved)
                    state.cfg = saved
                    state.add_log("info", "config", f"HDMI 环出已保存至 v{saved['config_version']}（模拟，不输出画面）")
                self._send_json(200, saved)
                return
            # Legacy imports omit this field and keep the default-off behavior.
            has_loopout = isinstance(body.get("vision"), dict) and "hdmi_loopout" in body["vision"]
            verr = validate_config(body)
            if verr:
                self._send_json(400, {"error": verr})
                return
            with state.lock:
                # R05/F03: 普通配置保存禁止修改生效模型 ID、权重摘要或清单摘要
                cur_det = state.cfg.get("detection", {})
                next_det = body.get("detection", {})
                if (
                    next_det.get("active_model_id", "") != cur_det.get("active_model_id", "")
                    or next_det.get("active_model_sha256", "") != cur_det.get("active_model_sha256", "")
                    or next_det.get("active_model_manifest_sha256", "") != cur_det.get("active_model_manifest_sha256", "")
                ):
                    self._send_json(
                        400,
                        {"error": "禁止通过普通配置保存更改生效模型（active_model_id / active_model_sha256 / active_model_manifest_sha256），请使用 POST /api/v1/models/switch"},
                    )
                    return
                # E03: 禁止通过普通配置保存关闭首次真实显示器 EDID 约束
                cur_req_fb = bool(state.cfg.get("system", {}).get("require_first_boot_edid", True))
                next_req_fb = bool(body.get("system", {}).get("require_first_boot_edid", True))
                if cur_req_fb and not next_req_fb:
                    self._send_json(403, {"error": "出厂强制首次真实显示器 1:1 EDID 约束不可通过普通配置保存关闭"})
                    return
                version = body.get("config_version", 0)
                if type(version) is not int:
                    self._send_json(400, {"error": "config_version 必须为整数"})
                    return
                if (has_loopout and version < state.cfg["config_version"]
                        and body["vision"]["hdmi_loopout"] != state.cfg["vision"]["hdmi_loopout"]):
                    self._send_json(409, {"error": "HDMI 环出设置已在其他页面更改，请刷新后再保存"})
                    return
                state._write_atomic(state.cfg_bak_path, state.cfg)
                body["config_version"] = state.cfg["config_version"] + 1
                body["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                state._write_atomic(state.cfg_path, body)
                state.cfg = body
                state._sync_mtkmbox_rules_locked()
                state.add_log("info", "config", f"配置已原子保存至 v{body['config_version']}")
                self._send_json(200, body)

    return Handler


def create_server(
    host: str,
    port: int,
    state_dir: str,
    static_dir: str,
    require_auth: bool = False,
    protect_writes: bool = False,
    enforce_first_boot_edid: bool = False,
) -> ThreadingHTTPServer:
    default_cfg = os.path.join(REPO_ROOT, "deploy", "config", "default.json")
    state = SimState(
        state_dir,
        default_cfg,
        static_dir,
        require_auth=require_auth,
        protect_writes=protect_writes,
        enforce_first_boot_edid=enforce_first_boot_edid,
    )
    return ThreadingHTTPServer((host, port), make_handler(state))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Mt血手算力盒子系统 离线模拟管理服务（非实板）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--state-dir", default=os.path.join(REPO_ROOT, "var", "dev_sim"))
    parser.add_argument("--static-dir", default=os.path.join(REPO_ROOT, "web", "dist"))
    parser.add_argument("--require-auth", action="store_true", help="开启管理员密码登录拦截（含只读页面）")
    parser.add_argument("--protect-writes", action="store_true", help="开启写操作管理员认证保护（R08）")
    args = parser.parse_args(argv)

    srv = create_server(
        args.host,
        args.port,
        args.state_dir,
        args.static_dir,
        require_auth=bool(args.require_auth),
        protect_writes=bool(args.protect_writes),
    )
    auth_mode = "AUTH-REQUIRED" if args.require_auth else "NO-AUTH DIRECT"
    print(f"[Mt血手算力盒子系统 SIMULATOR] http://{args.host}:{args.port} ({auth_mode} | SIMULATED — NOT BOARD LIVE)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
