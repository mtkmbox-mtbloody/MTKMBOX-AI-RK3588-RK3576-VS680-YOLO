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

set -euo pipefail
[[ $(uname -m) = aarch64 && $(python3 -c 'import sys;print(sys.version_info[:2])') = '(3, 11)' ]]
src=$(cd -- "${1:?private C source directory}" && pwd -P)
# Cython embeds __FILE__ in tracebacks. Never retain the caller's build directory.
out=${2:?output directory}
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for name in helper_main convert_model ota_updater network_manager edid_cloner feedback_sanitizer rknn_model_check; do
  gcc -O1 -fwrapv -fvisibility=hidden -ffile-prefix-map="$PWD"=. -ffile-prefix-map="$src"=csrc $(python3-config --includes) -c "$src/$name.c" -o "$tmp/$name.o"
done
gcc -s -Wl,-z,relro,-z,now "$tmp"/*.o -o "$tmp/aiyolo-helper" $(python3-config --embed --ldflags)
for name in convert_model ota_updater network_manager edid_cloner rknn_model_check; do
  "$tmp/aiyolo-helper" "$name" --help >/dev/null
done
install -m 0755 "$tmp/aiyolo-helper" "$out/aiyolo-helper"
