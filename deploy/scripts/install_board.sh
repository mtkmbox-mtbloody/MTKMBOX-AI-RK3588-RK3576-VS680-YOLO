#!/usr/bin/env bash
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

# Mt血手算力盒子系统 板端安装脚本（香橙派 5 Plus 4GB / RK3588 无桌面 Server Linux）
# R02 强校验：安装前检查全部 3 个可执行文件、架构、动态库、前端资源与脚本；缺件或服务启动失败立即非零退出。
set -euo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "错误: 请使用 sudo 运行此脚本" >&2
  exit 1
fi

RELEASE_DIR="${1:-.}"
INSTALL_ROOT="/opt/aiyolo"
ETC_DIR="/etc/aiyolo"
STATE_DIR="/var/lib/aiyolo"
BACKUP_DIR="/var/backups/aiyolo-releases/$(date +%Y%m%d_%H%M%S)"

# ---------- 1. 安装前完整性与架构强校验（缺件立即非零失败，绝不覆盖现有目录） ----------
resolve_bin() {
  local name="$1"
  local alt="$2"
  if [[ -f "$RELEASE_DIR/bin/$name" ]]; then
    echo "$RELEASE_DIR/bin/$name"
  elif [[ -f "$RELEASE_DIR/$alt" ]]; then
    echo "$RELEASE_DIR/$alt"
  else
    echo ""
  fi
}

BIN_VISION="$(resolve_bin aiyolo-vision build/vision/aiyolo-vision)"
BIN_MTKMBOX="$(resolve_bin aiyolo-mtkmbox build/mtkmbox/aiyolo-mtkmbox)"
BIN_CTL="$(resolve_bin aiyolo-ctl build/aiyolo-ctl)"

NATIVE_HELPERS=0
if [[ -f "$RELEASE_DIR/bin/aiyolo-helper" ]]; then
  NATIVE_HELPERS=1
fi
MISSING=()
[[ -n "$BIN_VISION" ]]  || MISSING+=("bin/aiyolo-vision")
[[ -n "$BIN_MTKMBOX" ]] || MISSING+=("bin/aiyolo-mtkmbox")
[[ -n "$BIN_CTL" ]]     || MISSING+=("bin/aiyolo-ctl")
[[ -f "$RELEASE_DIR/web/dist/index.html" ]] || MISSING+=("web/dist/index.html")
[[ -f "$RELEASE_DIR/deploy/config/default.json" ]] || MISSING+=("deploy/config/default.json")
[[ -f "$RELEASE_DIR/deploy/polkit/49-aiyolo-nm.rules" ]] || MISSING+=("deploy/polkit/49-aiyolo-nm.rules")
[[ -f "$RELEASE_DIR/deploy/polkit/49-aiyolo-nm.pkla" ]] || MISSING+=("deploy/polkit/49-aiyolo-nm.pkla")
[[ -f "$RELEASE_DIR/deploy/udev/99-aiyolo-rk3588.rules" ]] || MISSING+=("deploy/udev/99-aiyolo-rk3588.rules")

if [[ $NATIVE_HELPERS == 0 ]]; then
  for py_name in convert_model.py ota_updater.py network_manager.py feedback_sanitizer.py debug_capture.py edid_cloner.py; do
    [[ -f "$RELEASE_DIR/scripts/board/$py_name" ]] || MISSING+=("scripts/board/$py_name")
  done
fi
for unit_name in aiyolo-vision.service aiyolo-mtkmbox.service aiyolo-control.service; do
  [[ -f "$RELEASE_DIR/deploy/systemd/$unit_name" ]] || MISSING+=("deploy/systemd/$unit_name")
done

if [[ ${#MISSING[@]} -gt 0 ]]; then
  echo "错误: 发布目录 ($RELEASE_DIR) 缺少必需文件，已中止安装：" >&2
  for item in "${MISSING[@]}"; do
    echo "  - $item" >&2
  done
  echo "请先在项目根目录按 README 完成全部 3 个二进制与前端构建，或使用完整发布包。" >&2
  exit 2
fi

HOST_ARCH="$(uname -m)"
check_binary() {
  local p="$1"
  if [[ ! -r "$p" || ! -s "$p" ]]; then
    echo "错误: 二进制不可读或为空: $p" >&2
    exit 3
  fi
  if command -v file >/dev/null 2>&1; then
    local finfo
    finfo="$(file -b "$p")"
    if [[ "$HOST_ARCH" == "aarch64" && "$finfo" != *"ARM aarch64"* && "$finfo" != *"aarch64"* ]]; then
      echo "错误: 架构不匹配 ($HOST_ARCH): $p -> $finfo" >&2
      exit 3
    fi
    if [[ "$HOST_ARCH" == "x86_64" && "$finfo" != *"x86-64"* ]]; then
      echo "错误: 架构不匹配 ($HOST_ARCH): $p -> $finfo" >&2
      exit 3
    fi
  fi
  if command -v ldd >/dev/null 2>&1; then
    local ldd_out
    ldd_out="$(ldd "$p" 2>&1 || true)"
    if echo "$ldd_out" | grep -q "not found"; then
      echo "错误: 动态库缺失 ($p)：" >&2
      echo "$ldd_out" | grep "not found" >&2
      exit 3
    fi
  fi
}

check_binary "$BIN_VISION"
check_binary "$BIN_MTKMBOX"
check_binary "$BIN_CTL"
if [[ $NATIVE_HELPERS == 1 ]]; then
  check_binary "$RELEASE_DIR/bin/aiyolo-helper"
  "$RELEASE_DIR/bin/aiyolo-helper" network_manager --help >/dev/null
  "$RELEASE_DIR/bin/aiyolo-helper" edid_cloner --help >/dev/null
fi

# ---------- 2. 安装前强校验必需系统工具与推荐系统依赖（R02：缺 python3 / v4l2-ctl / udevadm / pkaction 时绝不静默覆盖旧安装） ----------
echo "[install] 检查必需运行依赖（python3 / v4l2-ctl / udevadm / pkaction）与推荐依赖（avahi-daemon / network-manager / python3-pil / python3-serial）..."
REQUIRED_PKGS=()
command -v python3 >/dev/null 2>&1 || REQUIRED_PKGS+=(python3)
command -v v4l2-ctl >/dev/null 2>&1 || REQUIRED_PKGS+=(v4l-utils)

command -v udevadm >/dev/null 2>&1 || REQUIRED_PKGS+=(udev)
OPTIONAL_PKGS=()
command -v avahi-daemon >/dev/null 2>&1 || OPTIONAL_PKGS+=(avahi-daemon)
command -v nmcli >/dev/null 2>&1 || OPTIONAL_PKGS+=(network-manager)
if ! command -v pkaction >/dev/null 2>&1; then
  if apt-cache show polkitd >/dev/null 2>&1; then
    REQUIRED_PKGS+=(polkitd)
  else
    REQUIRED_PKGS+=(policykit-1)
  fi
fi
if command -v python3 >/dev/null 2>&1; then
  python3 -c "import PIL" >/dev/null 2>&1 || OPTIONAL_PKGS+=(python3-pil)
  python3 -c "import serial" >/dev/null 2>&1 || OPTIONAL_PKGS+=(python3-serial)
else
  OPTIONAL_PKGS+=(python3-pil python3-serial)
fi

if [[ ${#REQUIRED_PKGS[@]} -gt 0 ]]; then
  echo "[install] 检测到缺少 EDID 绑定、设备访问或授权必需依赖: ${REQUIRED_PKGS[*]}" >&2
  if [[ "${AIYOLO_AUTO_APT:-0}" == "1" ]] && command -v apt-get >/dev/null 2>&1; then
    apt-get update && apt-get install -y "${REQUIRED_PKGS[@]}" "${OPTIONAL_PKGS[@]}"
  else
    echo "错误: 缺少必需依赖 (${REQUIRED_PKGS[*]})，已中止覆盖安装。" >&2
    echo "请先执行: sudo apt-get update && sudo apt-get install -y ${REQUIRED_PKGS[*]} ${OPTIONAL_PKGS[*]}" >&2
    echo "或使用自动安装模式: sudo AIYOLO_AUTO_APT=1 bash deploy/scripts/install_board.sh $RELEASE_DIR" >&2
    exit 5
  fi
elif [[ ${#OPTIONAL_PKGS[@]} -gt 0 ]]; then
  echo "[install] 提示：检测到缺少推荐功能依赖: ${OPTIONAL_PKGS[*]}（可能影响 Wi-Fi 配网、固定网址 .local 或部分诊断能力）"
  if [[ "${AIYOLO_AUTO_APT:-0}" == "1" ]] && command -v apt-get >/dev/null 2>&1; then
    apt-get update && apt-get install -y "${OPTIONAL_PKGS[@]}"
  else
    echo "[install] 如需自动安装，请使用: sudo AIYOLO_AUTO_APT=1 bash deploy/scripts/install_board.sh $RELEASE_DIR"
  fi
fi

# 二次复核必需命令确实可执行
for req_cmd in python3 v4l2-ctl udevadm pkaction; do
  if ! command -v "$req_cmd" >/dev/null 2>&1; then
    echo "错误: 必需命令 $req_cmd 仍不可用，已中止安装。" >&2
    exit 5
  fi
done
echo "[install] 已确认工具版本：$(python3 --version 2>&1) | $(v4l2-ctl --version 2>&1 | head -n 1 || true)"

# ---------- 3. 备份旧版并创建运行账号与权限隔离目录 ----------
if [[ -d "$INSTALL_ROOT" ]]; then
  echo "[install] 备份旧版本至 $BACKUP_DIR"
  mkdir -p "$BACKUP_DIR"
  cp -a "$INSTALL_ROOT" "$BACKUP_DIR/opt_aiyolo"
fi

if ! id -u aiyolo >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin aiyolo
fi
for grp in video render dialout; do
  getent group "$grp" >/dev/null || groupadd --system "$grp"
  usermod -aG "$grp" aiyolo
done

mkdir -p \
  "$INSTALL_ROOT/bin" \
  "$INSTALL_ROOT/web" \
  "$INSTALL_ROOT/scripts/board" \
  "$INSTALL_ROOT/scripts/m0" \
  "$ETC_DIR" \
  "$STATE_DIR/models" \
  "$STATE_DIR/calibration" \
  "$STATE_DIR/feedback/inbox" \
  "$STATE_DIR/feedback/quarantine" \
  "$STATE_DIR/debug_captures" \
  "$STATE_DIR/edid" \
  /var/backups/aiyolo-releases

install -m 0755 "$BIN_VISION" "$INSTALL_ROOT/bin/aiyolo-vision"
install -m 0755 "$BIN_MTKMBOX" "$INSTALL_ROOT/bin/aiyolo-mtkmbox"
install -m 0755 "$BIN_CTL" "$INSTALL_ROOT/bin/aiyolo-ctl"
if [[ -f "$RELEASE_DIR/bin/aiyolo-mouse-bridge" ]]; then
  install -m 0755 "$RELEASE_DIR/bin/aiyolo-mouse-bridge" "$INSTALL_ROOT/bin/aiyolo-mouse-bridge"
fi

if [[ $NATIVE_HELPERS == 1 ]]; then
  install -m 0755 "$RELEASE_DIR/bin/aiyolo-helper" "$INSTALL_ROOT/bin/aiyolo-helper"
else
  for py_name in convert_model.py ota_updater.py network_manager.py feedback_sanitizer.py debug_capture.py edid_cloner.py; do
    install -m 0755 "$RELEASE_DIR/scripts/board/$py_name" "$INSTALL_ROOT/scripts/board/$py_name"
  done
  if [[ -f "$RELEASE_DIR/scripts/m0/rknn_model_check.py" ]]; then
    install -m 0644 "$RELEASE_DIR/scripts/m0/rknn_model_check.py" "$INSTALL_ROOT/scripts/m0/rknn_model_check.py"
  fi
fi
# R08: 受信 OTA 公钥与程序目录独立权限管理（root:aiyolo 0640，服务账号只读，绝不可被自身覆盖）
chown root:aiyolo "$ETC_DIR"
chmod 750 "$ETC_DIR"
if [[ -f "$RELEASE_DIR/ota_pubkey.hex" ]]; then
  install -m 0640 -o root -g aiyolo "$RELEASE_DIR/ota_pubkey.hex" "$ETC_DIR/ota_pubkey.hex"
  echo "[install] 已部署受信 OTA Ed25519 公钥至 $ETC_DIR/ota_pubkey.hex (root 只读保护)"
else
  echo "[install] 提示：未提供 ota_pubkey.hex，远程在线增量更新将保持默认禁用状态直至部署 $ETC_DIR/ota_pubkey.hex。"
fi

mkdir -p /etc/polkit-1/rules.d
install -m 0644 "$RELEASE_DIR/deploy/polkit/49-aiyolo-nm.rules" /etc/polkit-1/rules.d/
if [[ -d /etc/polkit-1/localauthority ]]; then
  mkdir -p /etc/polkit-1/localauthority/50-local.d
  install -m 0644 "$RELEASE_DIR/deploy/polkit/49-aiyolo-nm.pkla" /etc/polkit-1/localauthority/50-local.d/
  echo "[install] 检测到旧版 policykit-1 localauthority 目录（如 Ubuntu 22.04），已同步部署 49-aiyolo-nm.pkla（配网/主机名/重启）。"
  echo "[install] 提示：旧版 polkit 0.105 不支持按单元名过滤 systemd 授权，建议优先使用 Debian 12 / Ubuntu 24.04 (6.1 BSP) 以启用完整单服务网页控制与 OTA 自动重启。"
fi

mkdir -p /etc/udev/rules.d
install -m 0644 "$RELEASE_DIR/deploy/udev/99-aiyolo-rk3588.rules" /etc/udev/rules.d/99-aiyolo-rk3588.rules
udevadm control --reload-rules
# Avoid replaying change events on unrelated serial and misc devices.
udevadm trigger --action=change --subsystem-match=dma_heap
for node in rknpu 'renderD*' rga mpp_service vpu_service; do
  udevadm trigger --action=change --sysname-match="$node"
done
for pid in 55d3 55d4; do
  udevadm trigger --action=change --subsystem-match=usb --attr-match=idVendor=1a86 --attr-match=idProduct="$pid"
done
for tty in /sys/class/tty/ttyACM* /sys/class/tty/ttyUSB* /sys/class/tty/ttyCH343USB*; do
  [[ -e "$tty/device" ]] || continue
  parent="$(readlink -f "$tty/device")"
  while [[ "$parent" == /sys/* ]]; do
    if [[ -r "$parent/idVendor" && -r "$parent/idProduct" ]]; then
      if [[ "$(<"$parent/idVendor")" == 1a86 && "$(<"$parent/idProduct")" =~ ^55d[34]$ ]]; then
        udevadm trigger --action=change "$tty"
      fi
      break
    fi
    parent="$(dirname "$parent")"
  done
done
udevadm settle --timeout=10
echo "[install] 已重载 RK3588 NPU/RGA/DMA-Heap/CH343 最小权限 udev 规则。"

if [[ ! -f "$INSTALL_ROOT/VERSION" ]]; then
  if [[ "$NATIVE_HELPERS" == 1 && -f "$RELEASE_DIR/VERSION" ]]; then
    install -m 0644 "$RELEASE_DIR/VERSION" "$INSTALL_ROOT/VERSION"
  else
    echo "1.0.0" > "$INSTALL_ROOT/VERSION"
  fi
fi
rm -rf "$INSTALL_ROOT/web/dist"
cp -a "$RELEASE_DIR/web/dist" "$INSTALL_ROOT/web/dist"

# The bundled template targets RK3588. Never rewrite an installed profile on update.
if [[ ! -e "$STATE_DIR/config.json" && ! -L "$STATE_DIR/config.json" ]]; then
  python3 -I - "$RELEASE_DIR/deploy/config/default.json" "$STATE_DIR/config.json" <<'PY'
import json
import os
from pathlib import Path
import sys
import tempfile

template, dest = map(Path, sys.argv[1:])
cfg = json.loads(template.read_text(encoding="utf-8"))
compatible = []
for source in ("/sys/firmware/devicetree/base/compatible", "/proc/device-tree/compatible"):
    try:
        compatible = Path(source).read_bytes().split(b"\0")
        if any(compatible):
            break
    except OSError:
        continue
if b"rockchip,rk3588" not in compatible:
    cfg["vision"].update(inference_mode="single_core", worker_threads=1, npu_core_mask="core0")

# Publish complete contents without replacing a configuration created concurrently.
with tempfile.NamedTemporaryFile(dir=dest.parent, mode="w", encoding="utf-8") as staged:
    json.dump(cfg, staged, ensure_ascii=False, indent=2)
    staged.write("\n")
    staged.flush()
    os.fchmod(staged.fileno(), 0o640)
    os.fsync(staged.fileno())
    try:
        os.link(staged.name, dest)
    except FileExistsError:
        pass
PY
fi

chown -R aiyolo:aiyolo "$STATE_DIR" "$INSTALL_ROOT" /var/backups/aiyolo-releases
chmod 750 "$STATE_DIR"

install -m 0644 "$RELEASE_DIR/deploy/systemd/aiyolo-mtkmbox.service" /etc/systemd/system/
if [[ -f "$RELEASE_DIR/deploy/systemd/aiyolo-mouse-bridge.service" ]]; then
  install -m 0644 "$RELEASE_DIR/deploy/systemd/aiyolo-mouse-bridge.service" /etc/systemd/system/
fi
install -m 0644 "$RELEASE_DIR/deploy/systemd/aiyolo-vision.service" /etc/systemd/system/
install -m 0644 "$RELEASE_DIR/deploy/systemd/aiyolo-control.service" /etc/systemd/system/

systemctl daemon-reload

# 新装默认 mtbox.local，升级时沿用现有配置的主机名。
BOX_HOSTNAME="$(python3 - "$STATE_DIR/config.json" <<'PY'
import json, re, sys
with open(sys.argv[1], encoding='utf-8') as f:
    name = json.load(f).get('network', {}).get('hostname') or 'mtbox'
if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', name):
    raise SystemExit('invalid network.hostname')
print(name)
PY
)"
if [[ $NATIVE_HELPERS == 1 ]]; then
  NET_CMD=("$INSTALL_ROOT/bin/aiyolo-helper" network_manager)
else
  NET_CMD=(python3 "$INSTALL_ROOT/scripts/board/network_manager.py")
fi
if [[ -x "$INSTALL_ROOT/scripts/board/network_manager.py" || $NATIVE_HELPERS == 1 ]]; then
  "${NET_CMD[@]}" setup-fixed --hostname "$BOX_HOSTNAME" --eth-iface auto --fallback-ip 192.168.168.50/24 || \
    echo "[install] 警告：setup-fixed 执行返回非零，请确认 NetworkManager 与 avahi-daemon 状态（如系统使用 Netplan networkd，请将 renderer 设为 NetworkManager）" >&2
fi

# R02: 严禁吞掉服务启动错误；启用并逐项核实三服务 active、IPC 套接字与 HTTP 状态，明确区分「等待首绑」与「硬件故障」
systemctl enable aiyolo-vision aiyolo-mtkmbox aiyolo-control
systemctl restart aiyolo-vision aiyolo-mtkmbox aiyolo-control

sleep 2
FAILED_UNITS=()
for u in aiyolo-vision aiyolo-mtkmbox aiyolo-control; do
  if ! systemctl is-active --quiet "$u"; then
    FAILED_UNITS+=("$u")
  fi
done
if [[ ${#FAILED_UNITS[@]} -gt 0 ]]; then
  echo "错误: 以下服务未能正常进入 active 状态: ${FAILED_UNITS[*]}" >&2
  echo "请执行 journalctl -u <服务名> -n 40 --no-pager 查看原因。" >&2
  exit 4
fi

IPC_WARN=()
[[ -S /run/aiyolo-vision/vision.sock ]] || IPC_WARN+=("/run/aiyolo-vision/vision.sock")
[[ -S /run/aiyolo-mtkmbox/mtkmbox.sock ]] || IPC_WARN+=("/run/aiyolo-mtkmbox/mtkmbox.sock")
if [[ ${#IPC_WARN[@]} -gt 0 ]]; then
  echo "[install] 警告: systemd 服务已 active，但尚未检测到 IPC 套接字: ${IPC_WARN[*]}" >&2
else
  echo "[install] IPC 套接字就绪: /run/aiyolo-vision/vision.sock, /run/aiyolo-mtkmbox/mtkmbox.sock"
fi

# 验证实际运行的认证设置。无需读取凭据或登录。
python3 - <<'AUTH_CHECK'
import json, time, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for attempt in range(10):
    try:
        with opener.open("http://127.0.0.1:80/api/v1/auth/status", timeout=2) as resp:
            auth = json.load(resp)
    except (OSError, ValueError):
        time.sleep(1)
        continue
    if not all(auth.get(k) is True for k in ("auth_required", "protect_writes", "physical_setup")):
        raise SystemExit("[install] 认证、写保护或首次实体配对未生效，请检查管理服务参数。")
    break
else:
    raise SystemExit("[install] 无法验证管理服务的认证状态。")
AUTH_CHECK

echo "[install] 安装与三服务开机自启验收通过。"
echo "[install] 固定访问地址：http://$BOX_HOSTNAME.local（兼容 http://$BOX_HOSTNAME.local:8080 与有线直连 http://192.168.168.50）"
echo "[install] 安全提示：管理页已启用认证和写保护，首次设置需实体配对。请仅在可信局域网使用。"
echo "[install] 内存与性能：4GB 板常态内存与 320×320 实测帧率待实板基线验证；首轮建议 PC 转换模型后板端导入 .rknn。"
