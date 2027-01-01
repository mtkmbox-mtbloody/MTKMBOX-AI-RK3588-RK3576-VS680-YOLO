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

"""PC 端 YOLOv8 模型包清单生成与校验辅助工具（可在拿到实板前预先准备好 RKNN 模型包）。

用法示例：
  python scripts/pc/prepare_yolov8_model.py \
    --id yolov8n-coco80-640-i8 \
    --name "YOLOv8n COCO80 INT8" \
    --model-file ./yolov8n_rk3588_i8.rknn \
    --classes person bicycle car ... \
    --output ./yolov8n_pkg/model.manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "m0")))
import rknn_model_check as rmc  # noqa: E402


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成并校验 Mt血手算力盒子系统 RKNN 模型包 manifest.json")
    parser.add_argument("--id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model-file", required=True, help="已转换的 .rknn 文件路径")
    parser.add_argument("--size", type=int, default=640, help=f"正方形输入尺寸（默认 640，需为 {rmc.MODEL_DIMENSION_RULE}）")
    parser.add_argument("--color-order", choices=["RGB", "BGR"], default="RGB")
    parser.add_argument("--quant-mode", choices=["int8_asymmetric_u8", "int8_symmetric", "fp16", "fp32"], default="int8_asymmetric_u8")
    parser.add_argument("--calibration", default="coco_val_subset_200")
    parser.add_argument("--layout", choices=["yolov8_dfl_3branch", "yolov8_dfl_3branch_score_sum", "yolov8_xywh_cls_flat"], default="yolov8_dfl_3branch")
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    if not os.path.isfile(args.model_file):
        print(f"错误: 找不到模型文件 {args.model_file}", file=sys.stderr)
        return 1

    decoder = "yolov8_dfl_v1" if "dfl" in args.layout else "yolov8_v1"
    sha = compute_sha256(args.model_file)
    manifest = {
        "schema_version": "1.0",
        "id": args.id,
        "name": args.name,
        "version": "1.0.0",
        "arch": "yolov8",
        "model_file": os.path.basename(args.model_file),
        "sha256": sha,
        "target_platform": "rk3588",
        "input": {
            "width": args.size,
            "height": args.size,
            "channels": 3,
            "color_order": args.color_order,
            "dtype": "uint8",
            "normalize": {"mean": [0, 0, 0], "std": [255, 255, 255]},
        },
        "quantization": {
            "mode": args.quant_mode,
            "calibration_dataset": args.calibration,
        },
        "output_layout": args.layout,
        "decoder_version": decoder,
        "default_conf": 0.25,
        "default_iou": 0.45,
        "classes": args.classes,
        "notes": "由 prepare_yolov8_model.py 生成并实测 SHA256。",
    }
    ok, errs = rmc.validate_manifest(manifest, model_path=args.model_file)
    if not ok:
        print(json.dumps({"valid": False, "errors": errs}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"valid": True, "output": args.output, "sha256": sha}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
