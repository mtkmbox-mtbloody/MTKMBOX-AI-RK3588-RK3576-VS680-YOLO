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

"""Mt血手算力盒子系统 香橙派 5 Plus (RK3588) 板端/PC 通用 YOLO 模型转换与打包工具。

支持输入格式：
- `.rknn`：直接核对、计算 SHA256 并生成标准 `manifest.json` 模型包。
- `.onnx`：调用本机 `rknn-toolkit2`（arm64 或 x86_64）编译为 RK3588 `.rknn` 模型包。
- `.pt`：先调用 `ultralytics` 导出静态 ONNX（需板端可用内存 >= 5GB，4GB 板建议在 PC 导出 ONNX 后上传），
          再经 `rknn-toolkit2` 编译为 `.rknn`。

支持全系列 YOLO 架构：
  yolov5 / yolov6 / yolov7 / yolov8 / yolov9 / yolov10 / yolo11 / yolo12 / yolo26 / yolox

输出协议：
- stdout 逐行输出 JSON 进度事件（便于 Go / Web 异步任务管理器实时解析）。
- `--dry-run-sim` 仅用于无板开发机离线验证流水线，会在输出与 manifest.notes 中明确标记 simulated。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
M0_DIR = REPO_ROOT / "scripts" / "m0"
if str(M0_DIR) not in sys.path:
    sys.path.insert(0, str(M0_DIR))

# Signed, application-local pure Python dependencies, never on the OTA helper path.
if Path("/opt/aiyolo/runtime/python/deps.zip").is_file():
    sys.path.insert(0, "/opt/aiyolo/runtime/python/deps.zip")

from rknn_model_check import (  # noqa: E402
    MODEL_DIMENSION_RULE,
    VALID_ARCHS,
    VALID_COLOR_ORDERS,
    VALID_LAYOUTS,
    is_valid_model_dimension,
    sha256_file,
    validate_manifest,
)


ALLOWED_EXTS = {".rknn", ".onnx", ".pt"}
ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
RESERVED_IDS = {".", "..", ".uploads", "index.json"}
DEFAULT_COCO_SAMPLE_CLASSES = ["person", "target"]
COCO80_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]
DEFAULT_YOLOV5_ANCHORS = [
    [10, 13, 16, 30, 33, 23],
    [30, 61, 62, 45, 59, 119],
    [116, 90, 156, 198, 373, 326],
]

ARCH_PROFILES: Dict[str, Dict[str, Any]] = {
    "yolo26": {
        "default_rknn_layout": "yolo26_direct_3branch",
        "default_flat_layout": "yolov8_xywh_cls_flat",
        "end2end_layout": "yolo26_end2end_xyxy",
        "rk3588_note": "RK3588 推荐架构：去 DFL 直接回归，默认导出 end2end=False 以避免旧版工具链 Top-K 回落 CPU",
    },
    "yolov8": {
        "default_rknn_layout": "yolov8_dfl_3branch",
        "default_flat_layout": "yolov8_xywh_cls_flat",
        "end2end_layout": "yolov8_xywh_cls_flat",
        "rk3588_note": "RK3588 生态最成熟，支持原生 INT8 阈值剪枝与 3 分支 DFL 解码",
    },
    "yolov5": {
        "default_rknn_layout": "yolov5_anchor_3branch",
        "default_flat_layout": "yolov5_xywh_obj_cls_flat",
        "end2end_layout": "yolov5_xywh_obj_cls_flat",
        "rk3588_note": "经典锚框版，支持 3 分支 Anchor 与扁平 obj*cls 解码",
    },
    "yolov6": {
        "default_rknn_layout": "yolo26_direct_3branch",
        "default_flat_layout": "yolov8_xywh_cls_flat",
        "end2end_layout": "yolov8_xywh_cls_flat",
        "rk3588_note": "RepVGG 骨架硬件友好，支持直接回归或扁平输出",
    },
    "yolov7": {
        "default_rknn_layout": "yolov5_anchor_3branch",
        "default_flat_layout": "yolov5_xywh_obj_cls_flat",
        "end2end_layout": "yolov5_xywh_obj_cls_flat",
        "rk3588_note": "经典锚框版，支持 3 分支 Anchor 与扁平 obj*cls 解码",
    },
    "yolov9": {
        "default_rknn_layout": "yolov8_dfl_3branch",
        "default_flat_layout": "yolov8_xywh_cls_flat",
        "end2end_layout": "yolov8_xywh_cls_flat",
        "rk3588_note": "GELAN 骨架精度高，请导出仅含主检测头的推理权重（去除辅助训练分支）",
    },
    "yolov10": {
        "default_rknn_layout": "yolov8_xywh_cls_flat",
        "default_flat_layout": "yolov8_xywh_cls_flat",
        "end2end_layout": "yolo26_end2end_xyxy",
        "rk3588_note": "端到端 NMS-Free 含 Top-K 算子，在 RK3588 上可能回落 CPU，建议实板评估延迟",
    },
    "yolo11": {
        "default_rknn_layout": "yolov8_dfl_3branch",
        "default_flat_layout": "yolov8_xywh_cls_flat",
        "end2end_layout": "yolov8_xywh_cls_flat",
        "rk3588_note": "兼容 YOLOv8 DFL/扁平解码，C2PSA 模块使延迟通常略高于 YOLOv8n",
    },
    "yolo12": {
        "default_rknn_layout": "yolov8_dfl_3branch",
        "default_flat_layout": "yolov8_xywh_cls_flat",
        "end2end_layout": "yolov8_xywh_cls_flat",
        "rk3588_note": "含 Area Attention 注意力算子，RK3588 NPU 吞吐可能明显低于 YOLOv8/YOLO26",
    },
    "yolox": {
        "default_rknn_layout": "yolov5_xywh_obj_cls_flat",
        "default_flat_layout": "yolov5_xywh_obj_cls_flat",
        "end2end_layout": "yolov5_xywh_obj_cls_flat",
        "rk3588_note": "无锚框解耦头，使用 obj*cls 扁平解码",
    },
}


def configure_utf8_stdio() -> None:
    """F09: 明确命令行标准输出/错误流使用 UTF-8，避免中文 Windows 默认 GBK 导致 JSON 解码报错。"""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def emit_event(progress: int, stage: str, message: str, **extra: Any) -> None:
    payload: Dict[str, Any] = {"progress": progress, "stage": stage, "message": message}
    payload.update(extra)
    line = json.dumps(payload, ensure_ascii=False) + "\n"
    buf = getattr(sys.stdout, "buffer", None)
    if buf is not None:
        buf.write(line.encode("utf-8"))
        buf.flush()
    else:
        sys.stdout.write(line)
        sys.stdout.flush()


def canonical_manifest_sha256(manifest: Dict[str, Any]) -> str:
    """F06: 计算与 Go store.go / C++ model_loader.hpp 逐字节一致的推理清单规范摘要。"""
    inp = manifest.get("input") or {}
    plat = str(manifest.get("target_platform") or "rk3588")
    arch = str(manifest.get("arch") or "yolov8")
    in_w = int(inp.get("width") or 640)
    in_h = int(inp.get("height") or 640)
    in_c = int(inp.get("channels") or 3)
    color_order = str(inp.get("color_order") or "RGB")
    dtype = str(inp.get("dtype") or "uint8")
    layout = str(manifest.get("output_layout") or "yolov8_dfl_3branch")
    decoder = str(manifest.get("decoder_version") or "yolov8_dfl_v1")
    classes = [str(c) for c in (manifest.get("classes") or [])]
    anchors = manifest.get("anchors") or []
    anc_groups = []
    for grp in anchors:
        if isinstance(grp, list):
            anc_groups.append(",".join(str(int(round(float(v) * 1000.0))) for v in grp))
    classes_str = "\x1f".join(classes)
    anchors_str = ";".join(anc_groups)
    payload = (
        f"id={manifest.get('id', '')}\n"
        f"sha256={str(manifest.get('sha256', '')).lower()}\n"
        f"target_platform={plat}\n"
        f"arch={arch}\n"
        f"input={in_w}x{in_h}x{in_c}:{color_order}:{dtype}\n"
        f"output_layout={layout}\n"
        f"decoder_version={decoder}\n"
        f"classes={classes_str}\n"
        f"anchors={anchors_str}\n"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def decoder_for_layout(layout: str) -> str:
    if layout in ("yolov5_xywh_obj_cls_flat", "yolov5_anchor_3branch"):
        return "yolov5_v1"
    if layout in ("yolov8_dfl_3branch", "yolov8_dfl_3branch_score_sum"):
        return "yolov8_dfl_v1"
    if layout == "yolov8_xywh_cls_flat":
        return "yolov8_v1"
    if layout in ("yolo26_direct_3branch", "yolo26_direct_3branch_score_sum"):
        return "yolo26_direct_v1"
    if layout == "yolo26_end2end_xyxy":
        return "yolo26_end2end_v1"
    raise ValueError(f"未知输出布局: {layout}")


def get_available_ram_gb() -> Optional[float]:
    """在 Linux 读取 /proc/meminfo 可用内存（GB）；非 Linux 返回 None。"""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        return None
    return None


def _parse_names_obj(raw: Any) -> Optional[List[str]]:
    if isinstance(raw, dict) and raw:
        try:
            items = sorted(raw.items(), key=lambda kv: int(kv[0]))
            return [str(v) for _, v in items]
        except Exception:
            return [str(v) for v in raw.values()]
    if isinstance(raw, (list, tuple)) and raw:
        return [str(v) for v in raw]
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        try:
            import ast

            parsed = ast.literal_eval(s)
            res = _parse_names_obj(parsed)
            if res:
                return res
        except Exception:
            pass
    return None


def inspect_onnx_metadata(
    onnx_path: Path, arch: str, end2end: bool = False, *, expected_size: Optional[int] = None, input_only: bool = False
) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "ok": True,
        "format": "onnx",
        "classes": [],
        "num_classes": 0,
        "source": "manual",
        "input_size": None,
        "output_layout": None,
        "note": "",
    }
    try:
        import onnx  # type: ignore
    except ImportError:
        info["note"] = "环境未安装 onnx，无法自动解析 ONNX 元数据"
        return info

    model = onnx.load(str(onnx_path), load_external_data=False)
    # 1. 输入尺寸
    if model.graph.input:
        inp0 = model.graph.input[0]
        if inp0.type.HasField("tensor_type"):
            dims = [int(d.dim_value) if d.HasField("dim_value") else -1 for d in inp0.type.tensor_type.shape.dim]
            if len(dims) == 4:
                height, width = dims[1:3] if dims[3] == 3 else dims[2:4]
                if expected_size is not None and any(d > 0 and d != expected_size for d in (height, width)):
                    raise ValueError(f"ONNX 输入尺寸 {width}×{height} 与所选 {expected_size}×{expected_size} 不符，请使用匹配的模型或重新导出")
                if height == width and is_valid_model_dimension(width):
                    info["input_size"] = width

    if input_only:
        return info

    # 2. 元数据 names（Ultralytics 导出 ONNX 自带）
    meta_names: Optional[List[str]] = None
    for prop in model.metadata_props:
        if prop.key == "names":
            meta_names = _parse_names_obj(prop.value)
            if meta_names:
                break

    # 3. 从输出张量维度推导类别数与布局
    outputs = model.graph.output
    n_out = len(outputs)
    shapes: List[List[int]] = []
    for out in outputs:
        dims = []
        if out.type.HasField("tensor_type"):
            for d in out.type.tensor_type.shape.dim:
                dims.append(int(d.dim_value) if d.HasField("dim_value") else -1)
        shapes.append(dims)

    inferred_nc = 0
    if n_out in (6, 9) and len(shapes) >= 2 and len(shapes[1]) >= 2 and shapes[1][1] > 0:
        inferred_nc = shapes[1][1]
    elif n_out == 3 and len(shapes) >= 1 and len(shapes[0]) >= 2 and shapes[0][1] > 15 and shapes[0][1] % 3 == 0:
        inferred_nc = shapes[0][1] // 3 - 5
    elif n_out == 1 and len(shapes[0]) >= 2:
        dims = shapes[0]
        last = dims[-1]
        mid = dims[1] if len(dims) >= 3 else dims[0]
        if last == 6 and (end2end or arch in ("yolo26", "yolov10")):
            inferred_nc = len(meta_names) if meta_names else 0
        elif arch in ("yolov5", "yolov7", "yolox") and last > 5 and last <= 2005:
            inferred_nc = last - 5
        elif mid > 4 and mid <= 2004 and (last <= 0 or last > mid):
            inferred_nc = mid - 4
        elif last > 4 and last <= 2004:
            inferred_nc = last - 4

    if meta_names:
        info["classes"] = meta_names
        info["num_classes"] = len(meta_names)
        info["source"] = "onnx_metadata"
        info["note"] = f"已从 ONNX 内置元数据读取 {len(meta_names)} 个类别名"
    elif inferred_nc > 0:
        if inferred_nc == 80:
            info["classes"] = list(COCO80_CLASSES)
            info["num_classes"] = 80
            info["source"] = "onnx_shape_coco80"
            info["note"] = "已从 ONNX 输出张量识别为 80 类，自动填充标准 COCO80 类别表（可自定义改名）"
        else:
            info["classes"] = [f"class_{i}" for i in range(inferred_nc)]
            info["num_classes"] = inferred_nc
            info["source"] = "onnx_shape_inferred"
            info["note"] = f"已从 ONNX 输出张量识别为 {inferred_nc} 类（ONNX 未内嵌标签名，已生成占位名，可按需改名）"
    else:
        info["note"] = "未能从 ONNX 静态维度确定类别数，请手动填写或留默认"

    nc_for_layout = info["num_classes"] or 80
    info["output_layout"] = inspect_onnx_layout(onnx_path, arch, nc_for_layout, end2end)
    return info


def inspect_model_file(input_path: Path, arch: str = "yolov8", end2end: bool = False) -> Dict[str, Any]:
    ext = input_path.suffix.lower()
    if ext == ".onnx":
        return inspect_onnx_metadata(input_path, arch, end2end)
    if ext == ".pt":
        info: Dict[str, Any] = {
            "ok": True,
            "format": "pt",
            "classes": [],
            "num_classes": 0,
            "source": "manual",
            "input_size": None,
            "output_layout": None,
            "note": "",
        }
        try:
            from ultralytics import YOLO  # type: ignore

            m = YOLO(str(input_path))
            names = _parse_names_obj(getattr(m, "names", None))
            if names:
                info["classes"] = names
                info["num_classes"] = len(names)
                info["source"] = "pt_names"
                info["note"] = f"已从 .pt 权重自动读取 {len(names)} 个内置训练类别"
            overrides = getattr(m, "overrides", None) or {}
            imgsz = overrides.get("imgsz")
            if isinstance(imgsz, (list, tuple)) and imgsz:
                imgsz = imgsz[0]
            if is_valid_model_dimension(imgsz):
                info["input_size"] = imgsz
            if not info["classes"]:
                info["note"] = ".pt 权重未包含 names 字段，请手动填写类别表"
        except Exception as exc:
            info["note"] = f"读取 .pt 元数据失败（{exc}），可手动填写类别表"
        return info
    return {
        "ok": True,
        "format": ext.lstrip("."),
        "classes": [],
        "num_classes": 0,
        "source": "rknn_manual",
        "input_size": None,
        "output_layout": None,
        "note": ".rknn 二进制权重不内嵌类别名，请从快捷预设选择或按训练顺序填写类别表",
    }


def inspect_onnx_layout(onnx_path: Path, arch: str, num_classes: int, end2end: bool) -> Optional[str]:
    """若环境安装了 onnx，按输出张量个数与维度自动识别最匹配的输出布局。"""
    try:
        import onnx  # type: ignore
    except ImportError:
        return None

    model = onnx.load(str(onnx_path))
    outputs = model.graph.output
    n_out = len(outputs)
    shapes: List[List[int]] = []
    for out in outputs:
        dims: List[int] = []
        if out.type.HasField("tensor_type"):
            for d in out.type.tensor_type.shape.dim:
                dims.append(int(d.dim_value) if d.HasField("dim_value") else -1)
        shapes.append(dims)

    if n_out == 9:
        c0 = shapes[0][1] if len(shapes[0]) >= 2 else -1
        return "yolo26_direct_3branch_score_sum" if c0 == 4 else "yolov8_dfl_3branch_score_sum"
    if n_out == 6:
        c0 = shapes[0][1] if len(shapes[0]) >= 2 else -1
        return "yolo26_direct_3branch" if c0 == 4 else "yolov8_dfl_3branch"
    if n_out == 3 and arch in ("yolov5", "yolov7"):
        return "yolov5_anchor_3branch"
    if n_out == 1 and len(shapes[0]) >= 2:
        dims = shapes[0]
        last = dims[-1]
        mid = dims[1] if len(dims) >= 3 else dims[0]
        if last == 6 and (end2end or arch in ("yolo26", "yolov10")):
            return "yolo26_end2end_xyxy"
        if last == 5 + num_classes:
            return "yolov5_xywh_obj_cls_flat"
        if last == 4 + num_classes or mid == 4 + num_classes:
            return "yolov8_xywh_cls_flat"
    return None


def resolve_layout(
    requested_layout: str,
    arch: str,
    ext: str,
    end2end: bool,
    onnx_path: Optional[Path],
    num_classes: int,
) -> str:
    if requested_layout != "auto":
        if requested_layout not in VALID_LAYOUTS:
            raise ValueError(f"不支持的 output_layout: {requested_layout}")
        return requested_layout

    if onnx_path is not None and onnx_path.is_file():
        detected = inspect_onnx_layout(onnx_path, arch, num_classes, end2end)
        if detected is not None:
            return detected

    profile = ARCH_PROFILES[arch]
    if end2end:
        return str(profile["end2end_layout"])
    if ext == ".pt":
        return str(profile["default_flat_layout"])
    return str(profile["default_rknn_layout"])


def collect_calibration_images(calib_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    if not calib_dir.is_dir():
        return []
    return sorted([p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])


def export_pt_to_onnx(
    pt_path: Path,
    work_dir: Path,
    size: int,
    arch: str,
    end2end: bool,
) -> Tuple[Path, Optional[List[str]]]:
    try:
        import torch  # type: ignore
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "板端未安装 PyTorch / ultralytics，无法直接转换 .pt；请先在 PC 导出静态 ONNX 后上传，或在板端 Python 环境安装 ultralytics。"
        ) from exc

    emit_event(25, "export_onnx", f"正在加载 {pt_path.name} ({arch}) 并导出 RK3588 专用分离头 {size}x{size} ONNX...")
    model = YOLO(str(pt_path))
    extracted_classes: Optional[List[str]] = None
    if hasattr(model, "names") and isinstance(model.names, dict) and model.names:
        extracted_classes = [str(model.names[k]) for k in sorted(model.names.keys())]

    target_onnx = work_dir / f"{pt_path.stem}.onnx"

    # RK3588 INT8 精度关键优化：对 YOLOv8/v9/11/12/26（非 end2end）导出 Rockchip 标准 6 输出分离头
    # [box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5]，彻底避免单输出扁平头把 [0..320] 坐标与 [0..1] 置信度混在
    # 同一 INT8 张量中导致量化步长 ~1.25 而清空全部检测框！同时激活 C++ 原生 INT8 零反量化极速解码。
    if arch in ("yolov8", "yolov9", "yolo11", "yolo12", "yolo26") and not end2end:
        try:
            py_model = model.model
            head = py_model.model[-1] if hasattr(py_model, "model") and len(py_model.model) > 0 else None
            if head is not None and hasattr(head, "cv2") and hasattr(head, "cv3") and getattr(head, "nl", 0) == 3:
                py_model.eval()
                if hasattr(py_model, "fuse"):
                    try:
                        py_model.fuse()
                    except Exception:
                        pass
                orig_forward = head.forward

                def _rknn_split_forward(x: Any) -> Any:
                    outs = []
                    for i in range(head.nl):
                        outs.append(head.cv2[i](x[i]))
                        outs.append(torch.sigmoid(head.cv3[i](x[i])))
                    return tuple(outs)

                head.forward = _rknn_split_forward
                try:
                    dummy = torch.zeros(1, 3, size, size, dtype=torch.float32)
                    out_names = ["box_p3", "cls_p3", "box_p4", "cls_p4", "box_p5", "cls_p5"]
                    with torch.no_grad():
                        torch.onnx.export(
                            py_model,
                            dummy,
                            str(target_onnx),
                            opset_version=12,
                            do_constant_folding=True,
                            input_names=["images"],
                            output_names=out_names,
                        )
                finally:
                    head.forward = orig_forward
                if target_onnx.is_file() and target_onnx.stat().st_size > 1024:
                    emit_event(42, "export_onnx_split", "已导出 RK3588 6 分支分离头 ONNX（独立 box/cls 量化尺度，精度与速度双优）")
                    return target_onnx, extracted_classes
        except Exception as split_exc:
            emit_event(35, "export_onnx_fallback", f"分离头导出回退标准导出: {split_exc}")

    export_kwargs: Dict[str, Any] = {
        "format": "onnx",
        "imgsz": size,
        "opset": 12,
        "simplify": False,
        "dynamic": False,
    }
    if arch in ("yolo26", "yolov10"):
        export_kwargs["end2end"] = end2end

    try:
        exported = model.export(**export_kwargs)
    except TypeError:
        export_kwargs.pop("end2end", None)
        exported = model.export(**export_kwargs)

    exported_path = Path(str(exported))
    if not exported_path.is_file():
        raise RuntimeError(f"ultralytics 导出未生成预期 ONNX 文件: {exported_path}")
    if exported_path.resolve() != target_onnx.resolve():
        shutil.copy2(exported_path, target_onnx)
    return target_onnx, extracted_classes


def convert_onnx_to_rknn(
    onnx_path: Path,
    rknn_path: Path,
    precision: str,
    color_order: str,
    calib_images: List[Path],
    work_dir: Path,
) -> str:
    try:
        from rknn.api import RKNN  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "当前环境未安装 rknn-toolkit2（Rockchip 官方 arm64/x86_64 wheel），无法编译 .onnx -> .rknn；请安装 rknn-toolkit2 或直接上传已编译的 .rknn 模型包。"
        ) from exc

    emit_event(55, "rknn_config", f"正在初始化 RKNN 工具链（平台=rk3588, 精度={precision}, 色序={color_order}）...")
    rknn = RKNN(verbose=False)
    try:
        mean_values = [[0, 0, 0]]
        std_values = [[255, 255, 255]]
        cfg_kwargs: Dict[str, Any] = {
            "mean_values": mean_values,
            "std_values": std_values,
            "target_platform": "rk3588",
        }
        if precision == "int8":
            cfg_kwargs["quantized_dtype"] = "w8a8"
        ret = rknn.config(**cfg_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.config 失败，返回码: {ret}")

        emit_event(65, "rknn_load", f"正在解析 ONNX 图结构: {onnx_path.name}")
        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx 失败，返回码: {ret}（若为 YOLO26/v10 含 Top-K 算子，请关闭 end2end 重新导出）")

        dataset_txt: Optional[str] = None
        do_quant = precision == "int8"
        # 保护单输出扁平 ONNX：若 ONNX 仅含 1 个合并输出（box 坐标与 cls 置信度共用张量），INT8 量化会把步长拉大到 >1.0 导致漏检；
        # 此时自动保留 FP16 精度编译并给出明确日志提示（.pt 上传已自动走 6 分支分离头，可满血 INT8）。
        if do_quant:
            try:
                import onnx as _onnx  # type: ignore

                _m = _onnx.load(str(onnx_path))
                if len(_m.graph.output) == 1:
                    do_quant = False
                    emit_event(
                        70,
                        "rknn_quant_guard",
                        "检测到单输出扁平 ONNX（坐标与置信度共用张量，整网 INT8 量化会导致置信度归零），已自动改用 FP16 保精度编译；如需满血 INT8 请直接上传 .pt 或 6/9 分支分离头 ONNX",
                    )
            except Exception:
                pass
        if do_quant:
            ds_path = work_dir / "calibration_dataset.txt"
            ds_path.write_text("\n".join(str(p.resolve()) for p in calib_images) + "\n", encoding="utf-8")
            dataset_txt = str(ds_path)

        emit_event(75, "rknn_build", f"正在编译 RK3588 NPU 图（量化={do_quant}，耗时视模型大小 15-90 秒）...")
        ret = rknn.build(do_quantization=do_quant, dataset=dataset_txt)
        if ret != 0:
            raise RuntimeError(f"rknn.build 失败，返回码: {ret}")

        emit_event(90, "rknn_export", f"正在写出 RKNN 权重文件: {rknn_path.name}")
        ret = rknn.export_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn 失败，返回码: {ret}")
    finally:
        rknn.release()

    try:
        import rknn as rknn_pkg  # type: ignore

        return str(getattr(rknn_pkg, "__version__", "2.x"))
    except Exception:
        return "2.x"


def parse_classes_arg(raw: str) -> List[str]:
    items = [s.strip() for s in raw.replace("\n", ",").split(",") if s.strip()]
    return items if items else list(DEFAULT_COCO_SAMPLE_CLASSES)


def convert_model(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        emit_event(0, "error", f"找不到输入模型文件: {input_path}")
        return 2

    ext = input_path.suffix.lower()
    if ext not in ALLOWED_EXTS:
        emit_event(0, "error", f"不支持的文件扩展名 {ext}（仅允许 .rknn / .onnx / .pt）")
        return 2

    arch = args.arch.strip().lower()
    if arch not in VALID_ARCHS:
        emit_event(0, "error", f"不支持的 YOLO 架构 {arch}，支持列表: {sorted(VALID_ARCHS)}")
        return 2

    model_id = args.id.strip()
    if not ID_PATTERN.match(model_id) or model_id in RESERVED_IDS or ".." in model_id:
        emit_event(0, "error", f"模型 ID 不合法（必须以字母/数字开头，仅允许单级目录名且禁止保留名与 ..）: {model_id}")
        return 2

    size = int(args.size)
    if not is_valid_model_dimension(size):
        emit_event(0, "error", f"输入尺寸必须为 {MODEL_DIMENSION_RULE}，当前为 {size}")
        return 2

    color_order = args.color_order.upper()
    if color_order not in VALID_COLOR_ORDERS:
        emit_event(0, "error", f"色序仅支持 RGB 或 BGR，当前为 {color_order}")
        return 2

    precision = args.precision.lower()
    if precision not in ("fp16", "int8"):
        emit_event(0, "error", f"量化精度仅支持 fp16 或 int8，当前为 {precision}")
        return 2

    emit_event(10, "validate", f"参数校验通过：输入={input_path.name}，架构={arch}，尺寸={size}，精度={precision}")

    # 内存护栏：.pt 在板端加载 PyTorch + Ultralytics 峰值内存较高，4GB 板支持中小模型（<=60MB），拦截极大模型或极低可用内存以防 OOM
    if ext == ".pt" and not args.dry_run_sim and not args.allow_low_ram:
        avail_gb = get_available_ram_gb()
        pt_mb = input_path.stat().st_size / (1024.0 * 1024.0)
        if avail_gb is not None and avail_gb < 1.2:
            emit_event(
                0,
                "error",
                f"板端可用内存仅 {avail_gb:.2f} GB（< 1.2 GB），当前无法安全转换 .pt；请释放内存或先在 PC 导出 .onnx 后上传。",
            )
            return 3
        if avail_gb is not None and avail_gb < 5.0 and pt_mb > 60.0:
            emit_event(
                0,
                "error",
                f"模型文件 {pt_mb:.1f} MB 较大且板端可用物理内存仅 {avail_gb:.2f} GB（< 5.0 GB），4GB 机型直接转换大模型 .pt 易 OOM；请先在 PC 导出 .onnx 后上传。",
            )
            return 3
        if avail_gb is not None and avail_gb < 5.0:
            emit_event(
                15,
                "low_ram_pt",
                f"板端可用物理内存 {avail_gb:.2f} GB，模型体积 {pt_mb:.1f} MB，正在执行 4GB 机型 .pt 兼容导出（大尺寸模型仍推荐先导出 .onnx）...",
            )

    # INT8 校准集守卫：无校准图时禁止静默生成损坏 INT8 权重
    calib_images: List[Path] = []
    calib_label = (args.calibration_label or "").strip()
    if ext in (".onnx", ".pt") and precision == "int8":
        if args.calibration_dir:
            calib_images = collect_calibration_images(Path(args.calibration_dir))
        if not calib_images:
            if args.dry_run_sim and calib_label:
                pass
            else:
                emit_event(
                    0,
                    "error",
                    "INT8 量化必须提供真实场景校准图片目录（--calibration-dir）；若暂无校准集，请先选择 FP16 零校准模式转换。",
                )
                return 4
        if not calib_label:
            calib_label = f"custom_calib_{len(calib_images)}imgs"
    elif precision == "int8" and not calib_label:
        calib_label = "prebuilt_rknn_int8"

    classes = parse_classes_arg(args.classes)
    output_root = Path(args.output_dir).resolve()
    model_dir = (output_root / model_id).resolve()
    if model_dir.parent != output_root:
        emit_event(0, "error", f"模型目标目录越界（已拦截目录穿越）: {model_id}")
        return 2
    model_dir.mkdir(parents=True, exist_ok=True)

    toolkit_ver = "2.x"
    used_onnx: Optional[Path] = None
    layout = ""

    try:
        with tempfile.TemporaryDirectory(prefix="aiyolo_conv_") as tmp_str:
            work_dir = Path(tmp_str)
            staged_rknn = work_dir / f"{model_id}.rknn"
            if ext == ".rknn":
                emit_event(50, "import_rknn", f"直接导入已编译 RKNN 权重: {input_path.name}")
                shutil.copy2(input_path, staged_rknn)
            elif args.dry_run_sim:
                emit_event(45, "simulate_convert", f"[离线仿真模式] 正在验证 {arch} ({ext} -> .rknn, {precision}) 转换打包流程...")
                src_sha = sha256_file(str(input_path))
                stub = (
                    f"AIYOLO_SIMULATED_RKNN_STUB\n"
                    f"arch={arch}\nsource={input_path.name}\nsource_sha256={src_sha}\n"
                    f"precision={precision}\nsize={size}\n"
                ).encode("utf-8")
                staged_rknn.write_bytes(stub)
                toolkit_ver = "simulated-dry-run"
            else:
                if ext == ".pt":
                    used_onnx, pt_classes = export_pt_to_onnx(input_path, work_dir, size, arch, bool(args.end2end))
                    if pt_classes and not args.classes_explicit:
                        classes = pt_classes
                else:
                    used_onnx = input_path
                    manual_classes = bool(args.classes_explicit or (args.classes or "").strip())
                    meta = inspect_onnx_metadata(
                        used_onnx, arch, bool(args.end2end), expected_size=size, input_only=manual_classes
                    )
                    if not manual_classes and meta.get("classes"):
                        classes = [str(c) for c in meta["classes"]]
                        emit_event(48, "inspect_classes", f"已自动识别 ONNX 模型类别（{len(classes)} 类）: {meta.get('note', '')}")
                toolkit_ver = convert_onnx_to_rknn(used_onnx, staged_rknn, precision, color_order, calib_images, work_dir)

            # 必须在临时目录清理前解析 used_onnx 的实际输出张量布局（如 .pt 导出的 6 分支分离头）
            layout = resolve_layout(args.layout, arch, ext, bool(args.end2end), used_onnx, len(classes))

            # T03: 按内容摘要生成不可变版本文件名 (<id>_<sha12>.rknn)，严禁覆盖已确认生效的同 ID 旧权重！
            file_sha = sha256_file(str(staged_rknn))
            rknn_filename = f"{model_id}_{file_sha[:12]}.rknn"
            rknn_path = model_dir / rknn_filename
            tmp_dst = model_dir / f".{rknn_filename}.{os.getpid()}.tmp"
            shutil.copy2(staged_rknn, tmp_dst)
            os.replace(tmp_dst, rknn_path)

            # 首次全新目录非 candidate-only 转换时同步保留兼容文件名 <id>.rknn（已存在或已有 confirmed_manifest 时绝不覆写！）
            compat_rknn = model_dir / f"{model_id}.rknn"
            has_confirmed_now = (model_dir / "confirmed_manifest.json").is_file()
            if not getattr(args, "candidate_only", False) and not has_confirmed_now and not compat_rknn.exists():
                tmp_compat = model_dir / f".{model_id}.compat.{os.getpid()}.tmp"
                shutil.copy2(staged_rknn, tmp_compat)
                os.replace(tmp_compat, compat_rknn)
    except Exception as exc:
        emit_event(0, "error", f"模型转换失败: {exc}")
        return 5

    if not layout:
        layout = resolve_layout(args.layout, arch, ext, bool(args.end2end), None, len(classes))
    decoder = decoder_for_layout(layout)

    quant_mode = "int8_asymmetric_u8" if precision == "int8" else "fp16"
    note_parts = [ARCH_PROFILES[arch]["rk3588_note"]]
    if args.dry_run_sim and ext != ".rknn":
        note_parts.insert(0, "[SIMULATED DRY-RUN] 仅离线验证转换与注册流程，不含真实 RK3588 NPU 权重")
    if args.notes:
        note_parts.append(args.notes.strip())

    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "id": model_id,
        "name": args.name.strip() or f"{arch.upper()} {size} ({precision.upper()})",
        "version": args.version.strip() or "1.0.0",
        "arch": arch,
        "model_file": rknn_filename,
        "sha256": file_sha,
        "target_platform": "rk3588",
        "rknn_toolkit_version": toolkit_ver,
        "input": {
            "width": size,
            "height": size,
            "channels": 3,
            "color_order": color_order,
            "dtype": "uint8",
            "normalize": {
                "mean": [0.0, 0.0, 0.0],
                "std": [255.0, 255.0, 255.0],
            },
        },
        "quantization": {
            "mode": quant_mode,
            "calibration_dataset": calib_label if precision == "int8" else "",
        },
        "output_layout": layout,
        "decoder_version": decoder,
        "default_conf": 0.25,
        "default_iou": 0.45,
        "classes": classes,
        "notes": " | ".join(note_parts),
    }
    if layout == "yolov5_anchor_3branch":
        manifest["anchors"] = DEFAULT_YOLOV5_ANCHORS

    ok, errs = validate_manifest(manifest, str(rknn_path))
    if not ok:
        emit_event(0, "error", f"生成清单校验失败: {'; '.join(errs)}")
        return 6

    manifest_msha = canonical_manifest_sha256(manifest)
    manifest["manifest_sha256"] = manifest_msha
    manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    # T03/F05/F06: 写入不可变候选清单 candidates/<manifest_sha256>/manifest.json 与兼容路径 candidates/<sha12>/manifest.json；
    # 若该 ID 已有 confirmed_manifest.json，或已存在其他版本的旧 manifest.json，绝不覆写正式启动文件 manifest.json！
    for sub_key in (manifest_msha, file_sha[:12]):
        cand_ver_dir = model_dir / "candidates" / sub_key
        cand_ver_dir.mkdir(parents=True, exist_ok=True)
        cand_ver_manifest = cand_ver_dir / "manifest.json"
        tmp_cm = cand_ver_manifest.with_suffix(".json.tmp")
        tmp_cm.write_text(manifest_json, encoding="utf-8")
        os.replace(tmp_cm, cand_ver_manifest)

    cand_latest = model_dir / "candidate_manifest.json"
    tmp_cl = cand_latest.with_suffix(".json.tmp")
    tmp_cl.write_text(manifest_json, encoding="utf-8")
    os.replace(tmp_cl, cand_latest)

    manifest_path = cand_latest
    has_confirmed = (model_dir / "confirmed_manifest.json").is_file()
    main_manifest = model_dir / "manifest.json"
    allow_write_main = not main_manifest.exists()
    if not allow_write_main and main_manifest.is_file():
        try:
            existing_m = json.loads(main_manifest.read_text(encoding="utf-8"))
            if isinstance(existing_m, dict) and canonical_manifest_sha256(existing_m) == manifest_msha:
                allow_write_main = True
        except Exception:
            allow_write_main = False
    if not getattr(args, "candidate_only", False) and not has_confirmed and allow_write_main:
        manifest_path = main_manifest
        tmp_m = manifest_path.with_suffix(".json.tmp")
        tmp_m.write_text(manifest_json, encoding="utf-8")
        os.replace(tmp_m, manifest_path)

    emit_event(
        100,
        "done",
        f"模型包 {model_id} 已就绪（arch={arch}, layout={layout}, decoder={decoder}, sha256={file_sha[:12]}...）",
        model_id=model_id,
        arch=arch,
        layout=layout,
        decoder=decoder,
        sha256=file_sha,
        manifest_path=str(manifest_path),
        rknn_path=str(rknn_path),
        simulated=bool(args.dry_run_sim and ext != ".rknn"),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mt血手算力盒子系统 RK3588 全系列 YOLO 模型转换与打包工具")
    p.add_argument("--input", required=True, help="输入模型路径（.rknn / .onnx / .pt）")
    p.add_argument("--output-dir", default="", help="模型库输出根目录（将写入 <output-dir>/<id>/）")
    p.add_argument("--id", default="", help="模型唯一 ID（如 yolo26n-640-fp16）")
    p.add_argument("--inspect-only", action="store_true", help="仅探测模型内置类别表、输入尺寸与布局并输出单行 JSON")
    p.add_argument("--name", default="", help="Web 界面展示名称")
    p.add_argument("--version", default="1.0.0", help="模型版本号")
    p.add_argument("--arch", default="yolo26", choices=sorted(VALID_ARCHS), help="YOLO 模型架构版本")
    p.add_argument("--precision", default="fp16", choices=["fp16", "int8"], help="RKNN 编译精度（无校准集时请选 fp16）")
    p.add_argument("--size", type=int, default=640, help=f"输入正方形边长（{MODEL_DIMENSION_RULE}）")
    p.add_argument("--color-order", default="RGB", choices=["RGB", "BGR"], help="输入通道顺序")
    p.add_argument("--classes", default="person,target", help="逗号分隔类别表（.pt 若含 names 且未显式覆盖将自动提取）")
    p.add_argument("--classes-explicit", action="store_true", help="强制使用 --classes 覆盖 .pt 内置类别名")
    p.add_argument("--layout", default="auto", help="输出布局（auto 或指定 VALID_LAYOUTS 之一）")
    p.add_argument("--end2end", action="store_true", help="仅 YOLO26/YOLOv10：启用端到端 NMS-Free 导出（RK3588 默认关闭）")
    p.add_argument("--calibration-dir", default="", help="INT8 量化校准图片目录")
    p.add_argument("--calibration-label", default="", help="校准集说明标签")
    p.add_argument("--notes", default="", help="附加备注")
    p.add_argument("--allow-low-ram", action="store_true", help="跳过 5GB 内存护栏检查（谨慎使用）")
    p.add_argument("--candidate-only", action="store_true", help="仅写入候选清单与不可变版本权重，绝不触碰正式 manifest.json")
    p.add_argument("--dry-run-sim", action="store_true", help="离线仿真模式：不调用真实 RKNN 编译，仅校验流水线与清单")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    configure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.inspect_only:
        in_path = Path(args.input).resolve()
        if not in_path.is_file():
            sys.stdout.write(json.dumps({"ok": False, "error": f"找不到模型文件: {in_path}"}, ensure_ascii=False) + "\n")
            return 2
        res = inspect_model_file(in_path, arch=args.arch.strip().lower(), end2end=bool(args.end2end))
        sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
        return 0
    if not args.output_dir or not args.id:
        emit_event(0, "error", "缺少必需参数 --output-dir 或 --id")
        return 2
    return convert_model(args)


if __name__ == "__main__":
    sys.exit(main())
