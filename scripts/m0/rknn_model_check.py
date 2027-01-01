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

"""AIyolo M0 RKNN 模型包校验、坐标映射与 YOLOv8 解码对比工具。

功能：
1. `validate`: 校验模型包 `manifest.json`（字段、输入尺寸、色序、量化、输出布局、解码器、类别表、可选 SHA256 实文件核对）。
2. `decode-compare`: 使用相同的 ROI + Letterbox 坐标映射与 YOLOv8 解码器比对 PC 浮点参考与 NPU 量化输出，计算匹配 IoU、类别一致率与 mAP50 绝对差值。

纯 Python 标准库实现，可在无 NPU 的 Windows/Linux 开发机直接运行和单元测试。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass, asdict
from typing import Any, List, Optional, Sequence, Tuple


VALID_ARCHS = {"yolov5", "yolov6", "yolov7", "yolov8", "yolov9", "yolov10", "yolo11", "yolo12", "yolo26", "yolox"}
VALID_COLOR_ORDERS = {"RGB", "BGR"}
VALID_DTYPES = {"uint8", "int8", "fp16", "fp32"}
VALID_QUANT_MODES = {"int8_asymmetric_u8", "int8_symmetric", "fp16", "fp32"}
VALID_LAYOUTS = {
    "yolov5_xywh_obj_cls_flat",
    "yolov5_anchor_3branch",
    "yolov8_dfl_3branch",
    "yolov8_dfl_3branch_score_sum",
    "yolov8_xywh_cls_flat",
    "yolo26_direct_3branch",
    "yolo26_direct_3branch_score_sum",
    "yolo26_end2end_xyxy",
}
VALID_DECODERS = {"yolov5_v1", "yolov8_v1", "yolov8_dfl_v1", "yolo26_direct_v1", "yolo26_end2end_v1"}
MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
RESERVED_MODEL_IDS = {".", "..", ".uploads", "index.json"}
MODEL_DIMENSION_RULE = "160..1280 且是 32 的倍数"


def is_valid_model_dimension(value: Any) -> bool:
    return isinstance(value, int) and 160 <= value <= 1280 and value % 32 == 0


def is_valid_model_id(mid: str) -> bool:
    return bool(
        isinstance(mid, str)
        and MODEL_ID_RE.match(mid)
        and mid not in RESERVED_MODEL_IDS
        and ".." not in mid
        and "/" not in mid
        and "\\" not in mid
    )


@dataclass(frozen=True)
class RoiRect:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class LetterboxTransform:
    input_width: int
    input_height: int
    scale: float
    pad_x: float
    pad_y: float


@dataclass(frozen=True)
class DetectionBox:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str = ""


def compute_roi_px(
    src_w: int,
    src_h: int,
    mode: str,
    x: float,
    y: float,
    w: float,
    h: float,
    pixel_width: int = 0,
    pixel_height: int = 0,
) -> RoiRect:
    """将 ROI 配置（full / rect / center_px）转换为像素矩形并严格裁剪到原图范围（保证宽高 >= 1）。"""
    if src_w < 1 or src_h < 1:
        raise ValueError(f"非法源尺寸: {src_w}x{src_h}")
    if mode == "full":
        return RoiRect(0, 0, src_w, src_h)
    if mode == "center_px":
        req_w = int(pixel_width) if int(pixel_width) > 0 else 320
        req_h = int(pixel_height) if int(pixel_height) > 0 else 320
        rw = max(1, min(src_w, req_w))
        rh = max(1, min(src_h, req_h))
        rx = (src_w - rw) // 2
        ry = (src_h - rh) // 2
        return RoiRect(rx, ry, rw, rh)
    rx = max(0, min(src_w - 1, int(round(x * src_w))))
    ry = max(0, min(src_h - 1, int(round(y * src_h))))
    rw = max(1, min(src_w - rx, int(round(w * src_w))))
    rh = max(1, min(src_h - ry, int(round(h * src_h))))
    return RoiRect(rx, ry, rw, rh)


def compute_letterbox(roi_w: int, roi_h: int, dst_w: int, dst_h: int) -> LetterboxTransform:
    """计算居中等比缩放补边参数（不扭曲宽高比）。"""
    if roi_w < 1 or roi_h < 1 or dst_w < 1 or dst_h < 1:
        raise ValueError("ROI 或目标张量尺寸必须 >= 1")
    scale = min(dst_w / float(roi_w), dst_h / float(roi_h))
    new_w = roi_w * scale
    new_h = roi_h * scale
    pad_x = (dst_w - new_w) * 0.5
    pad_y = (dst_h - new_h) * 0.5
    return LetterboxTransform(dst_w, dst_h, scale, pad_x, pad_y)


def map_source_to_model(px: float, py: float, roi: RoiRect, lb: LetterboxTransform) -> Tuple[float, float]:
    """正向映射：原图像素坐标 → 模型输入张量坐标。"""
    mx = (px - roi.x) * lb.scale + lb.pad_x
    my = (py - roi.y) * lb.scale + lb.pad_y
    return mx, my


def map_box_model_to_source(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    roi: RoiRect,
    lb: LetterboxTransform,
    src_w: int,
    src_h: int,
) -> Optional[Tuple[float, float, float, float]]:
    """反向映射：模型输入张量检测框 → 原图像素坐标并裁剪边界（含 ROI 偏移还原）。"""
    sx1 = (x1 - lb.pad_x) / lb.scale + roi.x
    sy1 = (y1 - lb.pad_y) / lb.scale + roi.y
    sx2 = (x2 - lb.pad_x) / lb.scale + roi.x
    sy2 = (y2 - lb.pad_y) / lb.scale + roi.y

    # 先确保左上 <= 右下，再裁剪至 ROI 与原图交集
    if sx1 > sx2:
        sx1, sx2 = sx2, sx1
    if sy1 > sy2:
        sy1, sy2 = sy2, sy1

    min_x = float(max(0, roi.x))
    min_y = float(max(0, roi.y))
    max_x = float(min(src_w, roi.x + roi.width))
    max_y = float(min(src_h, roi.y + roi.height))

    cx1 = max(min_x, min(max_x, sx1))
    cy1 = max(min_y, min(max_y, sy1))
    cx2 = max(min_x, min(max_x, sx2))
    cy2 = max(min_y, min(max_y, sy2))

    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return (round(cx1, 3), round(cy1, 3), round(cx2, 3), round(cy2, 3))


def box_iou(a: DetectionBox, b: DetectionBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def nms_class_aware(boxes: Sequence[DetectionBox], iou_threshold: float, max_detections: int = 100) -> List[DetectionBox]:
    """按类别独立执行 NMS，输出按置信度降序截断。"""
    sorted_boxes = sorted(boxes, key=lambda b: b.score, reverse=True)
    kept: List[DetectionBox] = []
    for cand in sorted_boxes:
        suppressed = False
        for prev in kept:
            if prev.class_id == cand.class_id and box_iou(prev, cand) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
            if len(kept) >= max_detections:
                break
    return kept


def softmax(vals: Sequence[float]) -> List[float]:
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    s = sum(exps)
    return [e / s for e in exps]


def decode_yolov8_flat(
    rows: Sequence[Sequence[float]],
    classes: Sequence[str],
    conf_threshold: float,
    iou_threshold: float,
    roi: RoiRect,
    lb: LetterboxTransform,
    src_w: int,
    src_h: int,
    enabled_class_ids: Optional[Sequence[int]] = None,
    max_detections: int = 100,
) -> List[DetectionBox]:
    """解码 flat `[cx, cy, w, h, cls0, cls1, ...]` 格式的 YOLOv8 输出。"""
    num_cls = len(classes)
    allowed = set(enabled_class_ids) if enabled_class_ids else None
    candidates: List[DetectionBox] = []
    for row in rows:
        if len(row) != 4 + num_cls:
            raise ValueError(f"输出列数 {len(row)} 与 4+类别数({4 + num_cls}) 不匹配")
        best_cid = -1
        best_score = -1.0
        for cid in range(num_cls):
            if allowed is not None and cid not in allowed:
                continue
            sc = float(row[4 + cid])
            if sc > best_score:
                best_score = sc
                best_cid = cid
        if best_cid < 0 or best_score < conf_threshold:
            continue
        cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        mapped = map_box_model_to_source(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5, roi, lb, src_w, src_h)
        if mapped is None:
            continue
        x1, y1, x2, y2 = mapped
        candidates.append(DetectionBox(x1, y1, x2, y2, round(best_score, 5), best_cid, classes[best_cid]))
    return nms_class_aware(candidates, iou_threshold, max_detections)


def decode_yolov8_dfl_cell(
    dfl_logits: Sequence[float],
    grid_x: int,
    grid_y: int,
    stride: int,
    reg_max: int = 16,
) -> Tuple[float, float, float, float]:
    """解码单个网格点的 DFL 4 方向分布至模型输入坐标系 (x1, y1, x2, y2)。"""
    if len(dfl_logits) != 4 * reg_max:
        raise ValueError(f"DFL 长度必须为 {4 * reg_max}，实际为 {len(dfl_logits)}")
    dists: List[float] = []
    for side in range(4):
        chunk = dfl_logits[side * reg_max : (side + 1) * reg_max]
        probs = softmax(chunk)
        dist = sum(i * p for i, p in enumerate(probs))
        dists.append(dist)
    cx = grid_x + 0.5
    cy = grid_y + 0.5
    x1 = (cx - dists[0]) * stride
    y1 = (cy - dists[1]) * stride
    x2 = (cx + dists[2]) * stride
    y2 = (cy + dists[3]) * stride
    return x1, y1, x2, y2


def dequant_affine_i8(q: int, zp: int, scale: float) -> float:
    return (float(q) - float(zp)) * float(scale)


def decode_yolov8_dfl_3branch_i8(
    box_nchw: Sequence[int],
    box_zp: int,
    box_scale: float,
    cls_nchw: Sequence[int],
    cls_zp: int,
    cls_scale: float,
    grid_h: int,
    grid_w: int,
    stride: int,
    classes: Sequence[str],
    conf_threshold: float,
    iou_threshold: float,
    roi: RoiRect,
    lb: LetterboxTransform,
    src_w: int,
    src_h: int,
    score_sum_nchw: Optional[Sequence[int]] = None,
    sum_zp: int = 0,
    sum_scale: float = 1.0,
    reg_max: int = 16,
    enabled_class_ids: Optional[Sequence[int]] = None,
    max_detections: int = 100,
) -> Tuple[List[DetectionBox], int]:
    """原生 INT8 阈值剪枝单分支 DFL 解码参考（返回检测框与被跳过背景网格数）。"""
    hw = grid_h * grid_w
    dfl_ch = 4 * reg_max
    num_cls = len(classes)
    allowed = set(enabled_class_ids) if enabled_class_ids else None
    cls_q_th = max(-128, min(127, int(math.floor(conf_threshold / cls_scale + cls_zp))))
    use_sum = score_sum_nchw is not None and sum_scale > 0
    sum_q_th = max(-128, min(127, int(math.floor(conf_threshold / sum_scale + sum_zp)))) if use_sum else -128

    candidates: List[DetectionBox] = []
    skipped_cells = 0
    for gy in range(grid_h):
        for gx in range(grid_w):
            idx = gy * grid_w + gx
            if use_sum and int(score_sum_nchw[idx]) < sum_q_th:  # type: ignore[index]
                skipped_cells += 1
                continue
            best_cid = -1
            best_q = cls_q_th - 1
            for cid in range(num_cls):
                if allowed is not None and cid not in allowed:
                    continue
                q = int(cls_nchw[cid * hw + idx])
                if q > best_q:
                    best_q = q
                    best_cid = cid
            if best_cid < 0 or best_q < cls_q_th:
                skipped_cells += 1
                continue
            best_score = dequant_affine_i8(best_q, cls_zp, cls_scale)
            if best_score < conf_threshold:
                skipped_cells += 1
                continue
            dfl_buf = [dequant_affine_i8(int(box_nchw[ch * hw + idx]), box_zp, box_scale) for ch in range(dfl_ch)]
            bx1, by1, bx2, by2 = decode_yolov8_dfl_cell(dfl_buf, gx, gy, stride, reg_max)
            mapped = map_box_model_to_source(bx1, by1, bx2, by2, roi, lb, src_w, src_h)
            if mapped is None:
                continue
            x1, y1, x2, y2 = mapped
            candidates.append(DetectionBox(x1, y1, x2, y2, round(best_score, 5), best_cid, classes[best_cid]))
    return nms_class_aware(candidates, iou_threshold, max_detections), skipped_cells


def decode_yolo26_direct_3branch_i8(
    box_nchw: Sequence[int],
    box_zp: int,
    box_scale: float,
    cls_nchw: Sequence[int],
    cls_zp: int,
    cls_scale: float,
    grid_h: int,
    grid_w: int,
    stride: int,
    classes: Sequence[str],
    conf_threshold: float,
    iou_threshold: float,
    roi: RoiRect,
    lb: LetterboxTransform,
    src_w: int,
    src_h: int,
    score_sum_nchw: Optional[Sequence[int]] = None,
    sum_zp: int = 0,
    sum_scale: float = 1.0,
    enabled_class_ids: Optional[Sequence[int]] = None,
    max_detections: int = 100,
) -> Tuple[List[DetectionBox], int]:
    """YOLO26 去 DFL 直接 4 通道 (l,t,r,b) 原生 INT8 剪枝解码参考（零 Softmax/exp）。"""
    hw = grid_h * grid_w
    num_cls = len(classes)
    active_cls = [c for c in range(num_cls) if enabled_class_ids is None or c in enabled_class_ids]
    cls_q_th = max(-128, min(127, int(math.floor(conf_threshold / cls_scale + cls_zp))))
    use_sum = score_sum_nchw is not None and sum_scale > 0
    sum_q_th = max(-128, min(127, int(math.floor(conf_threshold / sum_scale + sum_zp)))) if use_sum else -128
    box_lut = [max(0.0, dequant_affine_i8(q, box_zp, box_scale)) for q in range(-128, 128)]

    candidates: List[DetectionBox] = []
    skipped = 0
    for gy in range(grid_h):
        for gx in range(grid_w):
            idx = gy * grid_w + gx
            if use_sum and int(score_sum_nchw[idx]) < sum_q_th:  # type: ignore[index]
                skipped += 1
                continue
            best_cid = -1
            best_q = cls_q_th - 1
            for cid in active_cls:
                q = int(cls_nchw[cid * hw + idx])
                if q > best_q:
                    best_q = q
                    best_cid = cid
            if best_cid < 0 or best_q < cls_q_th:
                skipped += 1
                continue
            best_score = dequant_affine_i8(best_q, cls_zp, cls_scale)
            if best_score < conf_threshold:
                skipped += 1
                continue
            dl = box_lut[int(box_nchw[0 * hw + idx]) + 128]
            dt = box_lut[int(box_nchw[1 * hw + idx]) + 128]
            dr = box_lut[int(box_nchw[2 * hw + idx]) + 128]
            db = box_lut[int(box_nchw[3 * hw + idx]) + 128]
            cx, cy = gx + 0.5, gy + 0.5
            mapped = map_box_model_to_source(
                (cx - dl) * stride, (cy - dt) * stride, (cx + dr) * stride, (cy + db) * stride,
                roi, lb, src_w, src_h,
            )
            if mapped is None:
                continue
            x1, y1, x2, y2 = mapped
            candidates.append(DetectionBox(x1, y1, x2, y2, round(best_score, 5), best_cid, classes[best_cid]))
    return nms_class_aware(candidates, iou_threshold, max_detections), skipped


def decode_yolo26_end2end_xyxy(
    rows: Sequence[Sequence[float]],
    classes: Sequence[str],
    conf_threshold: float,
    roi: RoiRect,
    lb: LetterboxTransform,
    src_w: int,
    src_h: int,
    enabled_class_ids: Optional[Sequence[int]] = None,
    max_detections: int = 100,
) -> List[DetectionBox]:
    """YOLO26 NMS-Free [x1, y1, x2, y2, score, class_id] 解码参考（跳过 NMS）。"""
    allowed = set(enabled_class_ids) if enabled_class_ids else None
    out: List[DetectionBox] = []
    for row in rows:
        if len(row) < 6:
            continue
        score = float(row[4])
        if score < conf_threshold:
            continue
        cid = int(round(float(row[5])))
        if cid < 0 or cid >= len(classes):
            continue
        if allowed is not None and cid not in allowed:
            continue
        mapped = map_box_model_to_source(float(row[0]), float(row[1]), float(row[2]), float(row[3]), roi, lb, src_w, src_h)
        if mapped is None:
            continue
        x1, y1, x2, y2 = mapped
        out.append(DetectionBox(x1, y1, x2, y2, round(score, 5), cid, classes[cid]))
        if len(out) >= max_detections:
            break
    out.sort(key=lambda b: b.score, reverse=True)
    return out


def decode_yolov5_flat(
    rows: Sequence[Sequence[float]],
    classes: Sequence[str],
    conf_threshold: float,
    iou_threshold: float,
    roi: RoiRect,
    lb: LetterboxTransform,
    src_w: int,
    src_h: int,
    enabled_class_ids: Optional[Sequence[int]] = None,
    max_detections: int = 100,
) -> List[DetectionBox]:
    """解码 YOLOv5 / YOLOv7 / YOLOX 扁平 `[cx, cy, w, h, obj, cls0, ...]` 输出（score = obj * cls）。"""
    num_cls = len(classes)
    allowed = set(enabled_class_ids) if enabled_class_ids else None
    candidates: List[DetectionBox] = []
    for row in rows:
        if len(row) != 5 + num_cls:
            raise ValueError(f"YOLOv5/v7/YOLOX 输出列数 {len(row)} 与 5+类别数({5 + num_cls}) 不匹配")
        obj = float(row[4])
        if obj < conf_threshold:
            continue
        best_cid = -1
        best_cls = -1.0
        for cid in range(num_cls):
            if allowed is not None and cid not in allowed:
                continue
            sc = float(row[5 + cid])
            if sc > best_cls:
                best_cls = sc
                best_cid = cid
        if best_cid < 0:
            continue
        score = obj * best_cls
        if score < conf_threshold:
            continue
        cx, cy, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        mapped = map_box_model_to_source(cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5, roi, lb, src_w, src_h)
        if mapped is None:
            continue
        x1, y1, x2, y2 = mapped
        candidates.append(DetectionBox(x1, y1, x2, y2, round(score, 5), best_cid, classes[best_cid]))
    return nms_class_aware(candidates, iou_threshold, max_detections)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def decode_yolov5_anchor_3branch(
    branches: Sequence[dict[str, Any]],
    classes: Sequence[str],
    conf_threshold: float,
    iou_threshold: float,
    roi: RoiRect,
    lb: LetterboxTransform,
    src_w: int,
    src_h: int,
    enabled_class_ids: Optional[Sequence[int]] = None,
    max_detections: int = 100,
) -> List[DetectionBox]:
    """解码 YOLOv5 / YOLOv7 3 分支 Anchor NCHW 输出（rknn_model_zoo 规范）。

    每个 branch 字典包含: tensor_nchw, grid_h, grid_w, stride, anchors ([aw0,ah0,...]), apply_sigmoid(可选)。
    """
    num_cls = len(classes)
    prop_box_size = 5 + num_cls
    allowed = set(enabled_class_ids) if enabled_class_ids else None
    candidates: List[DetectionBox] = []
    for br in branches:
        tensor = br["tensor_nchw"]
        gh = int(br["grid_h"])
        gw = int(br["grid_w"])
        stride = float(br["stride"])
        anchors = [float(a) for a in br["anchors"]]
        apply_sig = bool(br.get("apply_sigmoid", False))
        hw = gh * gw
        num_anchors = len(anchors) // 2
        for a in range(num_anchors):
            ch_base = a * prop_box_size
            aw, ah = anchors[a * 2], anchors[a * 2 + 1]
            for gy in range(gh):
                for gx in range(gw):
                    idx = gy * gw + gx
                    raw_obj = float(tensor[(ch_base + 4) * hw + idx])
                    obj = _sigmoid(raw_obj) if apply_sig else raw_obj
                    if obj < conf_threshold:
                        continue
                    best_cid = -1
                    best_cls = -1.0
                    for cid in range(num_cls):
                        if allowed is not None and cid not in allowed:
                            continue
                        raw_sc = float(tensor[(ch_base + 5 + cid) * hw + idx])
                        sc = _sigmoid(raw_sc) if apply_sig else raw_sc
                        if sc > best_cls:
                            best_cls = sc
                            best_cid = cid
                    if best_cid < 0:
                        continue
                    score = obj * best_cls
                    if score < conf_threshold:
                        continue
                    tx = float(tensor[(ch_base + 0) * hw + idx])
                    ty = float(tensor[(ch_base + 1) * hw + idx])
                    tw = float(tensor[(ch_base + 2) * hw + idx])
                    th = float(tensor[(ch_base + 3) * hw + idx])
                    if apply_sig:
                        tx, ty, tw, th = _sigmoid(tx), _sigmoid(ty), _sigmoid(tw), _sigmoid(th)
                    cx = (tx * 2.0 - 0.5 + gx) * stride
                    cy = (ty * 2.0 - 0.5 + gy) * stride
                    bw = ((tw * 2.0) ** 2) * aw
                    bh = ((th * 2.0) ** 2) * ah
                    mapped = map_box_model_to_source(
                        cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5, roi, lb, src_w, src_h
                    )
                    if mapped is None:
                        continue
                    x1, y1, x2, y2 = mapped
                    candidates.append(DetectionBox(x1, y1, x2, y2, round(score, 5), best_cid, classes[best_cid]))
    return nms_class_aware(candidates, iou_threshold, max_detections)


def compute_ap50(preds: Sequence[DetectionBox], gts: Sequence[DetectionBox], num_classes: int) -> float:
    """计算单组样本在 IoU >= 0.50 下的简易 mAP50（仅统计有 GT 的类别）。"""
    aps: List[float] = []
    for cid in range(num_classes):
        cls_gts = [g for g in gts if g.class_id == cid]
        if not cls_gts:
            continue
        cls_preds = sorted([p for p in preds if p.class_id == cid], key=lambda b: b.score, reverse=True)
        matched = [False] * len(cls_gts)
        tp: List[int] = []
        fp: List[int] = []
        for p in cls_preds:
            best_i = -1
            best_iou = 0.0
            for idx, g in enumerate(cls_gts):
                if matched[idx]:
                    continue
                iou = box_iou(p, g)
                if iou > best_iou:
                    best_iou = iou
                    best_i = idx
            if best_i >= 0 and best_iou >= 0.5:
                matched[best_i] = True
                tp.append(1)
                fp.append(0)
            else:
                tp.append(0)
                fp.append(1)
        cum_tp = 0
        cum_fp = 0
        prec: List[float] = []
        rec: List[float] = []
        for t, f in zip(tp, fp):
            cum_tp += t
            cum_fp += f
            prec.append(cum_tp / (cum_tp + cum_fp))
            rec.append(cum_tp / len(cls_gts))
        # 单调包络积分
        ap = 0.0
        prev_r = 0.0
        for i in range(len(rec)):
            max_p = max(prec[i:])
            ap += max_p * (rec[i] - prev_r)
            prev_r = rec[i]
        aps.append(ap)
    return round(sum(aps) / len(aps), 5) if aps else 1.0


def compare_detection_sets(
    ref_boxes: Sequence[DetectionBox],
    npu_boxes: Sequence[DetectionBox],
    classes: Sequence[str],
    gt_boxes: Optional[Sequence[DetectionBox]] = None,
    iou_match_threshold: float = 0.5,
) -> dict[str, Any]:
    """比较浮点参考与 NPU 量化结果（IoU 偏差、漏检/误检、mAP50 绝对降幅）。"""
    matched_ious: List[float] = []
    used_npu: set[int] = set()
    mismatched_ref = 0
    for r in ref_boxes:
        best_idx = -1
        best_iou = 0.0
        for idx, n in enumerate(npu_boxes):
            if idx in used_npu or n.class_id != r.class_id:
                continue
            iou = box_iou(r, n)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0 and best_iou >= iou_match_threshold:
            used_npu.add(best_idx)
            matched_ious.append(best_iou)
        else:
            mismatched_ref += 1

    extra_npu = len(npu_boxes) - len(used_npu)
    result: dict[str, Any] = {
        "ref_count": len(ref_boxes),
        "npu_count": len(npu_boxes),
        "matched_count": len(matched_ious),
        "missed_from_ref": mismatched_ref,
        "extra_in_npu": extra_npu,
        "mean_matched_iou": round(sum(matched_ious) / len(matched_ious), 5) if matched_ious else (1.0 if not ref_boxes and not npu_boxes else 0.0),
        "min_matched_iou": round(min(matched_ious), 5) if matched_ious else 0.0,
    }
    if gt_boxes is not None:
        ref_map = compute_ap50(ref_boxes, gt_boxes, len(classes))
        npu_map = compute_ap50(npu_boxes, gt_boxes, len(classes))
        drop_pct_pts = round((ref_map - npu_map) * 100.0, 3)
        result.update({
            "ref_map50": ref_map,
            "npu_map50": npu_map,
            "map50_drop_pct_points": drop_pct_pts,
            "meets_2pp_threshold": drop_pct_pts <= 2.0,
        })
    return result


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_manifest(manifest: dict[str, Any], model_path: Optional[str] = None) -> Tuple[bool, List[str]]:
    """严格校验 RKNN 模型包清单字段一致性与兼容性。"""
    errors: List[str] = []
    required = [
        "schema_version", "id", "name", "arch", "model_file", "sha256",
        "target_platform", "input", "quantization", "output_layout",
        "decoder_version", "classes",
    ]
    for key in required:
        if key not in manifest:
            errors.append(f"缺少必填字段: {key}")

    if manifest.get("schema_version") != "1.0":
        errors.append("schema_version 必须为 '1.0'")
    if not is_valid_model_id(str(manifest.get("id", ""))):
        errors.append("id 格式非法（必须以字母/数字开头，仅允许单级目录名且禁止 .. 或保留名）")
    if manifest.get("target_platform") != "rk3588":
        errors.append(f"目标平台不匹配: {manifest.get('target_platform')}（仅支持 rk3588）")
    if manifest.get("arch") not in VALID_ARCHS:
        errors.append(f"不支持的模型架构: {manifest.get('arch')}")
    model_file = str(manifest.get("model_file", ""))
    if not model_file.endswith(".rknn"):
        errors.append("model_file 必须以 .rknn 结尾")
    sha = str(manifest.get("sha256", ""))
    if len(sha) != 64 or not all(c in "0123456789abcdefABCDEF" for c in sha):
        errors.append("sha256 必须为 64 位十六进制字符串")

    inp = manifest.get("input", {})
    if not isinstance(inp, dict):
        errors.append("input 必须是对象")
    else:
        for dim in ("width", "height"):
            v = inp.get(dim)
            if not is_valid_model_dimension(v):
                errors.append(f"input.{dim} 必须为 {MODEL_DIMENSION_RULE}，当前为 {v}")
        if inp.get("channels") != 3:
            errors.append("input.channels 必须为 3")
        if inp.get("color_order") not in VALID_COLOR_ORDERS:
            errors.append(f"input.color_order 不合法: {inp.get('color_order')}")
        if inp.get("dtype") not in VALID_DTYPES:
            errors.append(f"input.dtype 不合法: {inp.get('dtype')}")
        norm = inp.get("normalize", {})
        if not isinstance(norm, dict) or len(norm.get("mean", [])) != 3 or len(norm.get("std", [])) != 3:
            errors.append("input.normalize.mean / std 必须是长度为 3 的数组")
        elif any(float(s) <= 0 for s in norm.get("std", [])):
            errors.append("input.normalize.std 必须全部 > 0")

    quant = manifest.get("quantization", {})
    if not isinstance(quant, dict) or quant.get("mode") not in VALID_QUANT_MODES:
        errors.append(f"quantization.mode 不合法: {quant.get('mode') if isinstance(quant, dict) else quant}")
    elif quant.get("mode", "").startswith("int8") and not quant.get("calibration_dataset"):
        errors.append("INT8 量化模型必须声明 calibration_dataset")

    layout = manifest.get("output_layout")
    decoder = manifest.get("decoder_version")
    if layout not in VALID_LAYOUTS:
        errors.append(f"不支持的输出布局 output_layout: {layout}")
    if decoder not in VALID_DECODERS:
        errors.append(f"不支持的解码器版本 decoder_version: {decoder}")
    if layout in ("yolov5_xywh_obj_cls_flat", "yolov5_anchor_3branch") and decoder != "yolov5_v1":
        errors.append(f"输出布局 {layout} 需要 decoder_version=yolov5_v1")
    if layout in ("yolov8_dfl_3branch", "yolov8_dfl_3branch_score_sum") and decoder != "yolov8_dfl_v1":
        errors.append(f"输出布局 {layout} 需要 decoder_version=yolov8_dfl_v1")
    if layout == "yolov8_xywh_cls_flat" and decoder != "yolov8_v1":
        errors.append("输出布局 yolov8_xywh_cls_flat 需要 decoder_version=yolov8_v1")
    if layout in ("yolo26_direct_3branch", "yolo26_direct_3branch_score_sum") and decoder != "yolo26_direct_v1":
        errors.append(f"输出布局 {layout} 需要 decoder_version=yolo26_direct_v1")
    if layout == "yolo26_end2end_xyxy" and decoder != "yolo26_end2end_v1":
        errors.append("输出布局 yolo26_end2end_xyxy 需要 decoder_version=yolo26_end2end_v1")

    classes = manifest.get("classes")
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) and c.strip() for c in classes):
        errors.append("classes 必须是非空字符串数组")

    anchors = manifest.get("anchors")
    if anchors is not None:
        if not isinstance(anchors, list) or len(anchors) != 3:
            errors.append("anchors 若提供则必须包含 3 组尺度锚框")
        else:
            for idx, group in enumerate(anchors):
                if (
                    not isinstance(group, list)
                    or len(group) < 2
                    or len(group) % 2 != 0
                    or any(not isinstance(v, (int, float)) or float(v) <= 0 for v in group)
                ):
                    errors.append(f"anchors[{idx}] 必须是偶数个正数")

    if model_path is not None:
        if not os.path.isfile(model_path):
            errors.append(f"找不到模型文件: {model_path}")
        else:
            actual_sha = sha256_file(model_path)
            if actual_sha.lower() != sha.lower():
                errors.append(f"SHA256 校验失败: 期望 {sha.lower()} 实际 {actual_sha.lower()}")

    return (len(errors) == 0, errors)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AIyolo M0 RKNN 模型包校验与解码比对工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="校验模型包 manifest.json 及可选 .rknn 文件")
    p_val.add_argument("--manifest", required=True)
    p_val.add_argument("--model-file", help="可选：待核对 SHA256 的 .rknn 文件")

    p_cmp = sub.add_parser("compare", help="对比参考浮点检测与 NPU 量化检测 JSON")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--npu", required=True)
    p_cmp.add_argument("--gt", help="可选：标注真值 JSON")
    p_cmp.add_argument("--classes", nargs="+", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "validate":
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        ok, errors = validate_manifest(manifest, args.model_file)
        print(json.dumps({"valid": ok, "errors": errors, "model_id": manifest.get("id")}, ensure_ascii=False, indent=2))
        return 0 if ok else 2

    with open(args.ref, "r", encoding="utf-8") as f:
        ref = [DetectionBox(**b) for b in json.load(f)["boxes"]]
    with open(args.npu, "r", encoding="utf-8") as f:
        npu = [DetectionBox(**b) for b in json.load(f)["boxes"]]
    gt = None
    if args.gt:
        with open(args.gt, "r", encoding="utf-8") as f:
            gt = [DetectionBox(**b) for b in json.load(f)["boxes"]]
    report = compare_detection_sets(ref, npu, args.classes, gt)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
