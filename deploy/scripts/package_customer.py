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

"""Build a customer application archive from an explicit list, never a live rootfs."""
import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PUBLIC_KEY = b"750a61fd78eaee54cedefadec156166b62059176b0a37eb2eba115e3abaf493e\n"
# Require review of changes to factory settings before updating this digest.
DEFAULT_SHA = "68f80e0cf6331d745f239dc695f2d0dbc85652e3abec8861dbbd10faad84afcd"
PROGRAMS = ("aiyolo-ctl", "aiyolo-vision", "aiyolo-mtkmbox", "aiyolo-helper")
FILES = [
    "deploy/config/default.json", "deploy/scripts/install_board.sh",
    "deploy/polkit/49-aiyolo-nm.rules", "deploy/polkit/49-aiyolo-nm.pkla",
    "deploy/udev/99-aiyolo-rk3588.rules",
    "web/dist/index.html", "web/dist/track.html", "web/dist/three-license.txt", "web/dist/mt-logo.png",
    *[f"deploy/systemd/{p}.service" for p in ("aiyolo-control", "aiyolo-vision", "aiyolo-mtkmbox")],

]
PRIVATE = re.compile(
    rb"/(?:Users|home|Volumes|private/var/folders)/[^/\s]+/|[A-Z]:\\Users\\|"
    rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|ssh-(?:ed25519|rsa) AAAA|"
    rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
    rb"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b|NOPASSWD\s*:|\.aiyolo-keys/|"
    rb"(?:192\.168\.|10\.[0-9]{1,3}\.|172\.(?:1[6-9]|2[0-9]|3[01])\.)[0-9]{1,3}\.[0-9]{1,3}", re.I)
EXAMPLES = {b"192.168.168.50", b"192.168.1.1", b"192.168.1.50"}


def check(name, data, deny):
    if name.endswith((".py", ".pyc", ".map", ".ts", ".vue", ".go", ".cpp", ".c")) or b"sourceMappingURL=" in data:
        raise ValueError(f"source or source map: {name}")
    # Only this fixed SSH policy line contains network ranges, never a device address.
    scan = data
    # The factory template is never installed as an always-on sudoers rule.
    if name == "usr/local/share/aiyolo-factory/mtbox-sudo.policy":
        if data != b"mtagent ALL=(ALL:ALL) NOPASSWD: ALL\n":
            raise ValueError("unexpected paired sudo policy")
        scan = b""
    if name == "usr/local/share/aiyolo-factory/mtbox.conf":
        line = b"AllowUsers mtagent@10.0.0.0/8 mtagent@172.16.0.0/12 mtagent@192.168.0.0/16 mtagent@169.254.0.0/16"
        if data.splitlines().count(line) != 1:
            raise ValueError("unexpected SSH address policy")
        scan = data.replace(line + b"\n", b"", 1)
    if not data or any(m.group() not in EXAMPLES for m in PRIVATE.finditer(scan)):
        raise ValueError(f"empty file or private marker: {name}")
    if any(value.lower() in scan.lower() for value in deny):
        raise ValueError(f"local identifier: {name}")


def read(root, name):
    path = root / name
    if path.resolve() != root.resolve() / name or not path.is_file():
        raise ValueError(f"not a regular input: {name}")
    return path.read_bytes()


def customer_control_service(template):
    """Reject insecure or ambiguous templates before adding the native helper."""
    lines = [line for line in template.decode().splitlines() if not line.lstrip().startswith("#")]
    starts = [i for i, line in enumerate(lines) if re.match(r"^\s*ExecStart\s*=", line)]
    if len(starts) != 1:
        raise ValueError("expected one control service command")
    index = starts[0]
    command = lines[index]
    flags = ["protect-writes", "require-auth", "physical-setup"]
    expected = " ".join("-" + name + "=true" for name in flags)
    if not command.endswith(" " + expected) or any(command.count("-" + name) != 1 for name in flags):
        raise ValueError("check customer authentication flags")
    lines[index] += " -python /opt/aiyolo/bin/aiyolo-helper"
    return ("\n".join(lines) + "\n").encode()


def collect(bins, deny):
    items = {name: read(ROOT, name) for name in FILES}
    cfg = items["deploy/config/default.json"]
    if hashlib.sha256(cfg).hexdigest() != DEFAULT_SHA:
        raise ValueError("review factory settings before packaging")
    settings = json.loads(cfg)
    settings["ota"]["channel"] = "beta"
    settings["ota"]["manifest_url"] = "https://mtkmbox-mtbloody.github.io/aiyolo-ota/opi5plus/v2/beta/update-manifest.json"
    items["VERSION"] = b"1.0.10-rc11\n"
    settings["feedback"].update(include_diagnostics_default=False, include_logs_default=False)
    items["deploy/config/default.json"] = (json.dumps(settings, ensure_ascii=False, indent=2) + "\n").encode()
    unit = "deploy/systemd/aiyolo-control.service"
    items[unit] = customer_control_service(items[unit])
    items[unit] = items[unit].replace(b"[Service]\n", b"[Service]\nEnvironment=YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=/tmp/mtbox-yolo OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1\n")
    vision = "deploy/systemd/aiyolo-vision.service"
    old_path = b"/opt/aiyolo/scripts/board/edid_cloner.py"
    if items[vision].count(old_path) != 1:
        raise ValueError("check vision helper")
    items[vision] = items[vision].replace(old_path, b"/opt/aiyolo/bin/aiyolo-helper")
    items[vision] = items[vision].replace(b"[Service]\n", b"[Service]\nEnvironment=LD_LIBRARY_PATH=/opt/aiyolo/runtime/lib\n")
    items["ota_pubkey.hex"] = PUBLIC_KEY
    for entry in ("index", "track"):
        for chunk in (entry, "PersonalCurve"):
            pattern = rb'="\./(assets/' + chunk.encode() + rb'-[\w-]+\.(?:js|css))"'
            assets = re.findall(pattern, items[f"web/dist/{entry}.html"])
            if sorted(Path(a.decode()).suffix for a in assets) != [".css", ".js"]:
                raise ValueError(f"unexpected web assets for {entry}/{chunk}")
            for asset in assets:
                name = "web/dist/" + asset.decode()
                items[name] = read(ROOT, name)
    for program in PROGRAMS:
        data = read(bins, program)
        if data[:6] != b"\x7fELF\x02\x01" or data[18:20] != b"\xb7\0":
            raise ValueError(f"not ARM64 ELF: {program}")
        items["bin/" + program] = data
    for name, data in items.items():
        check(name, data, deny)
    return items


def package(items, out, deny):
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "customer.gz"
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
                for name, data in sorted(items.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mode = 0o755 if name.startswith("bin/") or "/app/bin/" in name or name.endswith((".py", ".sh")) else 0o644
                    tar.addfile(info, io.BytesIO(data))
        with tarfile.open(path) as tar:
            if tar.getnames() != sorted(items):
                raise ValueError("archive member mismatch")
            for member in tar:
                if not member.isfile() or any((member.uid, member.gid, member.uname, member.gname, member.mtime, member.pax_headers)):
                    raise ValueError("unexpected metadata")
                data = tar.extractfile(member).read()
                check(member.name, data, deny)
                if data != items[member.name]:
                    raise ValueError("archive content mismatch")
        os.link(path, out)  # never overwrite a previous build


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bins", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--private-markers", type=Path, required=True)
    args = parser.parse_args()
    markers = [line.strip() for line in args.private_markers.read_bytes().splitlines() if line.strip()]
    if not markers:
        parser.error("provide nonempty local-only markers")
    files = collect(args.bins, markers)
    package(files, args.output, markers)
    print(len(files), "files verified, SHA256", hashlib.sha256(args.output.read_bytes()).hexdigest())
