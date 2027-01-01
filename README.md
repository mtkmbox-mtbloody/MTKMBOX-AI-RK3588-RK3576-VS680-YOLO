# MTKMBOX 开放式边缘算力盒子系统

<img src="web/public/mt-logo.png" width="80" alt="MTKMBOX Logo">

**MTKMBOX** · © MT血手哥 · [www.mtkmbox.com](https://www.mtkmbox.com)

**Orange Pi 5 Plus 4GB** · [下载 RC11 镜像 ZIP（876.9 MiB）](https://github.com/mtkmbox-mtbloody/aiyolo-ota/releases/download/opi5plus-v1.0.10-rc11/MTKMBOX-OrangePi5Plus-Bookworm-1.0.10-rc11.zip) · [发布说明与校验值](https://github.com/mtkmbox-mtbloody/MTKMBOX-AI-RK3588-RK3576-VS680-YOLO/releases/tag/opi5plus-v1.0.10-rc11) · [烧录教程](#start)

**RC11 预发布版尚未实板验收，请保留原卡。** 两个发布页共用 [aiyolo-ota 上的完整镜像](https://github.com/mtkmbox-mtbloody/aiyolo-ota/releases/tag/opi5plus-v1.0.10-rc11)，核对 SHA-256 后再烧录。

| 你的需求 | 选择 |
| --- | --- |
| 新装或需要四块 EDID 驱动 | **下载 RC11 完整镜像**。使用备用卡，初始化后重新配对并导入模型。[显示器核对方法](docs/EDID4.md) |
| 已有 RC3 至 RC10 的 beta 应用 | **在线更新应用**。标准 RC10 约下载 2.65 MB。保留模型及原有设置。使用 RC10 整卡的设备无需重刷 |
| 自行适配已有板厂系统 | 先读[编译说明](#linux)。应用读取当前驱动能力，其他板型请保留自身内核和设备树 |

新装识别到 RK3588 时默认 3 线程并发、丢弃过期旧帧、推理不限帧。通用 YOLOv8n 需要手动下载和转换，固定为 320×320 INT8。自定义模型推荐先试 320×320。速度优先可试 160×160，小目标可能更容易漏检。

保留[实验性 HDMI 软件环出](docs/HDMI_LOOPOUT.md)，默认关闭。核对上限请打开「硬件 → HDMI 输入 → 显示器信息（EDID）」。能写入更多描述块不保证支持其中的全部显示模式。

[已有设备如何升级](#upgrade) · [RC11 更新日志](docs/RC11-CHANGELOG.txt) · [RC10 旧镜像](https://github.com/mtkmbox-mtbloody/aiyolo-ota/releases/tag/opi5plus-v1.0.9-rc10) · [历史版本](https://github.com/mtkmbox-mtbloody/aiyolo-ota/releases)

<table>
  <tr>
    <td><img src="docs/images/qq-group.png" width="156" alt="MTKMBOX QQ 交流群二维码"></td>
    <td>
      <strong>QQ 交流群</strong> <code>488657333</code><br>
      用手机 QQ 扫码或搜索群号加入。<br>
      欢迎交流系统安装、开发板适配和二次开发。
    </td>
  </tr>
</table>

> 本系统是开放式边缘算力盒子系统。请勿用于任何违法违规行为或破坏性场景。请确保个人使用合法合规。

仅在获得授权的设备、网络和应用中使用。使用前请确认相关平台规则并尊重他人隐私。

项目原创代码采用 [CPAL-1.0](LICENSE)。请阅读[品牌与署名说明](TRADEMARKS.md)和[第三方组件说明](THIRD_PARTY.md)。上述合规提示不增加许可限制。

面向边缘算力盒子的本地视觉处理系统。包含管理服务、网页、视觉程序、板端 CH343 串口适配、部署工具及测试。外接透传盒子的 MCU 固件、个人配置与签名私钥不在此目录。

## 已装好板厂系统？让 AI Agent 帮你安装

推荐使用对应板厂提供的 **64 位 Linux Server 无桌面版**。盒子运行后台服务，用手机或电脑浏览器操作。省去桌面环境通常能减少常驻内存和图形负载，实际帧率与延迟仍取决于驱动、采集链路和模型。已有桌面系统也可先检查兼容性，无需卸载桌面。

1. 用板厂官方镜像启动自己的设备。已有可用系统可跳过烧录。保留原系统和恢复途径，先接好网线。
2. 解压本源码包，让可信的本地 AI Agent 打开含本 README 的目录。指定唯一目标设备，使用已授权的本地终端或 SSH 会话。不要把密码、令牌或私钥写入提示词。
3. 将下方一句话复制给能读取项目文件的 Agent。若它只能接收文字，直接复制 [AI-INSTALL.txt](AI-INSTALL.txt) 全文。

```text
请先阅读当前项目的 AI-INSTALL.txt 和 README.md，按 AI-INSTALL.txt 在我指定的盒子上完成兼容性检查、适配、构建、安装和验收。保留原系统与网络，不刷卡。只在需要我提供目标、实体确认、提权或决定有风险的变更时暂停。用简体中文报告实测结果和回滚方法。
```

4. 按 Agent 返回的地址打开管理页，自己完成[首次配对和检测](#connect)。先检查画面和模型，再启用需要的功能。仅编译成功或网页能打开，均不能证明 NPU 已正常工作。

## 开发板与系统支持范围

| 设备 | 当前支持程度 | 建议路线 |
| --- | --- | --- |
| Orange Pi 5 Plus 4GB（RK3588） | RC11 镜像对应板型，本版待实板验收 | 可直接使用下方客户镜像，或在板厂系统上安装应用 |
| 其他 RK3588 盒子 | 需按板型检查 | 使用各自板厂系统，核对采集接口、驱动、设备树和权限 |
| VS680 盒子（本教程指搭载 RK3576 的版本）及其他 RK3576 盒子 | 需适配并实板验证 | 保留板厂官方系统，优先按上方 Agent 指引检查平台和适配模型流程 |

**请按实际芯片选路线。** 在目标板 Linux 终端执行 `tr '\000' '\n' < /proc/device-tree/compatible`。若包含 `rockchip,rk3576`，走 RK3576 路线。若缺少设备树或信息不符，先查板厂型号资料。仅凭 VS680 名称不能判定芯片。

**RK3576 用户请注意**　当前模型导入校验与转换流程目前限定 RK3588。需要调整转换目标、模型校验和推理配置，使用适配本机的模型进行实测。请勿修改模型标签绕过校验。Agent 提示词支持一次委托，不能代替板厂驱动和实板验证。

**Orange Pi 5 Plus 镜像仅用于对应板型。** 其他板型请从各自厂商获取底层系统，本源码包不包含厂商镜像。

## 先选一条安装路线

本项目在本地处理 HDMI 输入，使用 RK3588 的 NPU 运行目标检测，通过浏览器配置模型、预览和外接串口设备。这里提供的是 **社区源码**。源码 ZIP 不能直接烧卡，不含操作系统、模型权重、外接透传盒子 MCU 固件或官方签名私钥。

| 你的情况 | 从这里开始 |
| --- | --- |
| 有 Orange Pi 5 Plus，想直接使用 | [用 MTKMBOX 客户镜像开机](#start) |
| 已经刷好客户镜像 | [接线、配对和首次检测](#connect) |
| 想自己编译，或已经装了其他 Linux | [选择底层系统并检查兼容性](#linux) |
| 想用一台显示器试用软件环出 | [查看接线、验收方法和可选构建步骤](docs/HDMI_LOOPOUT.md) |
| 没有开发板，想先看界面 | [本机模拟运行](#demo) |

<a id="start"></a>
## 用 MTKMBOX 客户镜像开机

1. 准备 Orange Pi 5 Plus、稳定电源、读卡器和一张可清空的 microSD 卡，建议 32 GB。首次实体配对还需要支持的透传盒子、鼠标及 USB 数据线。
2. 下载 [MTKMBOX RC11 完整镜像 ZIP（876.9 MiB）](https://github.com/mtkmbox-mtbloody/aiyolo-ota/releases/download/opi5plus-v1.0.10-rc11/MTKMBOX-OrangePi5Plus-Bookworm-1.0.10-rc11.zip)，在[预发布页](https://github.com/mtkmbox-mtbloody/MTKMBOX-AI-RK3588-RK3576-VS680-YOLO/releases/tag/opi5plus-v1.0.10-rc11)核对 ZIP 的 SHA-256。GitHub 自动生成的 Source code 仅含社区源码，无法烧录。
3. 用支持 ZIP64 的工具解压到能容纳单个 4 GiB 文件的非 FAT32 磁盘。找到 `.img`、`IMAGE-SHA256.txt` 和 `START-HERE.txt`。对 **解压后的 img 文件** 计算 SHA-256，和清单逐字对照。不一致请停止。
4. 用镜像写入工具选择该 img，再按容量和设备名核对目标卡。**写入会擦除整卡。** 先备份，写完让工具回读校验，安全弹出。电脑提示无法识别 Linux 分区时取消格式化。无需先刷原版 Debian。

在镜像所在目录运行以下命令，把文件名换成实际名称。

| 系统 | 校验命令 |
| --- | --- |
| Windows PowerShell | `Get-FileHash -Algorithm SHA256 ".\镜像文件名.img"` |
| macOS | `shasum -a 256 "镜像文件名.img"` |
| Linux | `sha256sum "镜像文件名.img"` |

<a id="connect"></a>
## 接线、配对和首次检测

1. **断电接线。** 插卡，用网线将板子接入路由器。鼠标接透传盒子，盒子的串口通信端用 USB 数据线接开发板 USB-A。先留空 HDMI IN。通电等待首次扩容和服务初始化，期间不要拔卡。
2. **打开管理页。** 手机或电脑接入同一可信局域网，打开 [mtbox.local](http://mtbox.local/)。打不开时，在路由器的 DHCP 列表查找 mtbox，浏览器访问分配到的 IP。管理页使用 HTTP，请勿映射到公网。
3. **完成客户版首次配对。** 设置至少 8 位的独立管理员密码，点击「开始配对」。按页面提示先松开所有鼠标按键，再在 25 秒内同时按住左右键 2 秒。超时后重新开始。日常使用无需开启 SSH。
4. **绑定显示器。** 先留空 HDMI IN，单台显示器接一个 HDMI OUT，在「硬件 → HDMI 输入」按提示完成 EDID 核验，再选择接法。
   - **普通复制显示**　显示器接回电脑，电脑另一路 HDMI 输出接开发板 HDMI IN，在电脑上选择复制显示。
   - **[软件环出](docs/HDMI_LOOPOUT.md)**　保留已核验的单台显示器接在板上一个 HDMI OUT，将电脑 HDMI 输出接到板上 HDMI IN，在「硬件 → HDMI 输入」开启「HDMI 软件环出」。环出显示整幅视频，无检测框，不传音频。切换会短暂中断采集。换屏前先关闭环出，确认输出停止后再换线。
5. **准备模型。** MTKMBOX 应用模型库出厂为空。底层系统保留板厂演示文件，未导入应用，也不会自动加载。在「模型库」导入适配 RK3588 和当前解码器的 RKNN，或在支持转换的客户镜像上点击「一键下载并转换」。下载会访问第三方镜像，转换会暂停检测。完成后试跑并切换到该模型。只加载可信模型。
6. **验证画面。** 在「检测」中先选全画面、全部类别，保存并开启检测。在「总览」确认输入分辨率、预览和检测框，再按需缩小区域。若使用 COCO 类别，可在 HDMI 源电脑打开「自动化」里的小车测试，选择 car（类别 2）。人物测试对应 person（类别 0）。自定义模型以其标签表为准。
7. **验证按键。** 查看硬件页的按键指示是否随按下和松开变化。首次建规则建议选「记录事件」并试运行，在总览的预览下方查看执行日志。仅在授权测试环境启用实际动作。

### 推理性能与模型选择

RC11 在全新安装且识别到 RK3588 时，默认用 3 个线程分别在 NPU 的 0、1、2 核处理不同视频帧，丢弃晚到的过期结果。推理不额外限帧，网页预览上限单独设置。已有配置会保留。识别不到板型或使用其他芯片时，安装脚本保留单线程起点。

- **调整线程**　进入「检测 → 采集与性能」，可选 1、2 或 3 线程、调整帧率上限并保存。加载模型后查看「推理线程（期望 / 实际）」。并发可提高吞吐量，单帧延迟不一定下降。建议用相同的输入、模型和场景对比推理 FPS、延迟和温度。
- **先试通用模型**　模型库提供按需下载和转换的 [YOLOv8n](https://docs.ultralytics.com/models/yolov8/)，默认测试规格为 320×320、INT8、[COCO 80 类](https://docs.ultralytics.com/datasets/detect/coco/)。新卡需要先准备模型。
- **优化自己的场景**　在「模型库 → 导入模型」选择针对目标训练的权重。先试 **320×320**，兼顾速度和细节。速度优先可试 **160×160**，但远处或较小的目标更容易漏检。用同一组样例比较漏检、误检和耗时。静态 ONNX 和已编译的 RKNN 需匹配原始尺寸，换尺寸请从源模型重新导出。

已有设备在线升级后保留原设置。如需启用三线程，请到「检测 → 采集与性能」，选择 3 线程和「丢弃过期旧帧」，将「推理帧率上限」拉到最左侧并保存。

如已启用 160×160 模型，回滚到 RC10 或更早版本前请先切回旧版支持的模型（例如 320×320）。回滚应用不会恢复模型和配置。

<a id="linux"></a>
## 选择底层系统并检查兼容性

**仅自行编译时需要阅读。** 已有 Linux 的用户先做兼容性检查，无需为了查看网页而重刷系统。

- **原版系统参考**　[Orange Pi 5 Plus 官方下载页](http://www.orangepi.org/html/hardWare/computerAndMicrocontrollers/service-and-support/Orange-Pi-5-plus.html) → Debian Image。RC11 已配套四块 EDID 内核，原版系统单独安装应用时沿用原驱动。底层参考为 Orange Pi 5 Plus Debian 12 Bookworm Server 1.2.2，Linux 6.1.99，ARM64。官网可用版本可能变化。请核对板型及厂商提供的校验信息。此处仅提供入口，不托管原版镜像。原版系统需要自行安装应用，首次登录请按厂商说明修改默认凭据。
- **同一板型的其他发行版**　先检查内核、设备树、HDMI RX、NPU、RGA 以及串口驱动。相同 CPU 架构不代表这些功能可用。没有验证所有 Ubuntu、Armbian 或其他 Debian 版本。
- **其他开发板或电脑**　不要刷写 Orange Pi 5 Plus 镜像，也不要直接执行本项目的板端安装脚本。先用模拟模式；移植需适配采集、推理后端、网络管理及启动服务。

在 Linux 板上检查环境。命令缺失时先安装对应工具，设备未识别时先排查驱动。

```bash
uname -m
uname -r
cat /etc/os-release
systemctl --version
v4l2-ctl --list-devices
ldconfig -p | grep -E 'librknnrt|librga|libturbojpeg'
ls -l /dev/ttyACM* /dev/ttyUSB* 2>/dev/null
```

确认架构为 aarch64，能找到 HDMI 采集设备。连接串口后再核对设备节点。仅有运行库还不够，编译需要与目标环境匹配的 Rockchip 开发头文件，包括 `rknn_api.h`、`im2d.h` 和 `rga.h`。详细步骤见[板端核验手册](docs/BRINGUP.md)。采集报告可能含设备标识，仅在本机保留。

<a id="demo"></a>
## 本机模拟运行

参考工具版本为 Node.js 24、npm、Python 3.11。解压后进入包含本 README 的目录。先构建网页，板端从源码安装也需要这一步。

```bash
cd web
npm ci --no-audit --no-fund
npm run typecheck
npm run build
cd ..
```

在项目根目录启动模拟服务。Windows 可将 python3 换成 python，PowerShell 如限制 npm 脚本可用 npm.cmd。

```bash
python3 tools/dev_server.py --host 127.0.0.1 --port 8080 --static-dir web/dist
```

打开 [本机模拟控制台](http://127.0.0.1:8080/)，按 Ctrl+C 结束。模拟画面和数据不代表实板性能。不要把模拟服务开放给其他设备。

<a id="build"></a>
## 在 Orange Pi 5 Plus 上从源码构建

以下是独立开发环境的应用安装流程，不生成可启动 SD 卡，不包含客户镜像的全部首次启动、SSH 配对服务或模型转换依赖。建议使用备用系统卡，并保留本地终端和网络恢复手段。

1. 准备 C++20 编译器、CMake 3.16 或更新版、Go 1.22、Python 3.11 以及上文的厂商 SDK。确保编译器和链接器能找到头文件与库。可选安装 TurboJPEG 开发包。试用环出时，先在 Linux 构建环境安装 `libdrm-dev` 提供的 DRM 头文件，并把下方 `-DAIYOLO_WITH_HDMI_LOOPOUT=AUTO` 改成 `ON`。默认自动探测，明确不需要时可选 `OFF`。
2. 按上节构建网页，确认有 `web/dist/index.html`。如在另一台电脑构建，将该目录完整复制到板端源码树的同一位置。
3. 在板端项目根目录执行下面的命令。任一步失败先停止，检查缺失依赖。4 GB 板建议用两个编译任务。

```bash
set -e
mkdir -p bin

# 1. 视觉服务（实板具备 librknnrt / librga 后开启对应开关）
cmake -S services/vision -B build/vision -DAIYOLO_WITH_RKNN=ON -DAIYOLO_WITH_RGA=ON -DAIYOLO_WITH_HDMI_LOOPOUT=AUTO -DAIYOLO_BUILD_TESTS=ON
cmake --build build/vision -j2
(cd build/vision && ctest --timeout 30 --output-on-failure)
install -m 0755 build/vision/aiyolo-vision bin/aiyolo-vision

# 2. 外接 mtkmbox CH343 串口监控服务
cmake -S services/mtkmbox-serial -B build/mtkmbox -DAIYOLO_BUILD_TESTS=ON
cmake --build build/mtkmbox -j2
(cd build/mtkmbox && ctest --timeout 30 --output-on-failure)
install -m 0755 build/mtkmbox/aiyolo-mtkmbox bin/aiyolo-mtkmbox

# 3. Go 控制面（纯标准库，子 shell 执行保证工作目录始终留在根目录）
(cd services/control-api && go test ./... && go vet ./... && go build -o ../../bin/aiyolo-ctl ./cmd/aiyolo-ctl)

```

### 安装与首次配对

板端管理服务默认启用登录认证、写保护和首次实体配对。请先接好受支持的透传盒子和鼠标，确认是自己管理的设备。只想体验网页可使用前面的本机模拟模式。不要向公网暴露管理端口。

安装会改写服务、设备权限、主机名及网络配置，可能中断远程连接。请从本地终端操作，先备份原系统。自动安装模式会使用 apt 安装缺少的系统依赖，不会补齐厂商 SDK。

```bash
grep -q '^ExecStart=.*-protect-writes=true -require-auth=true -physical-setup=true' deploy/systemd/aiyolo-control.service &&
  sudo AIYOLO_AUTO_APT=1 bash deploy/scripts/install_board.sh .
```

安装后用下列命令确认实际运行参数及三项服务状态。管理员登录和写保护应已开启，服务应为 active。安装程序还会通过本机认证状态接口核对设置。

```bash
systemctl show aiyolo-control -p ExecStart
systemctl is-active aiyolo-control aiyolo-vision aiyolo-mtkmbox
```

然后按[接线与首次检测](#connect)验证。自行部署前请规划独立更新通道，私钥只保存在离线签名环境。不要将官方更新直接用于自行改造的系统。

## 常见问题

| 现象 | 先检查 |
| --- | --- |
| 访问不到管理页 | 网线、路由器分配的 IP、访客网络隔离和管理服务状态。也可在设备 IP 后加 `:8080` |
| 网页没有画面 | 核对 HDMI IN 和 OUT，确认 EDID 已完成绑定。普通接法检查电脑复制显示，环出接法检查[输入与输出状态](docs/HDMI_LOOPOUT.md) |
| 桌面设为 1080p，盒子仍显示 4K | 在 Windows「高级显示」查看对应输出的活动信号模式和刷新率，核对显卡缩放及复制模式。网页预览 FPS、输入 Hz 和模型推理 FPS 是三项不同指标 |
| 有画面，无检测框 | 先确认已选用模型，再看类别、置信度和裁剪范围。模型输出数量不匹配时检查解码器 |
| 按键没反应 | 确认鼠标接在透传盒子上，使用数据线，检查串口握手及按键灯 |
| 编译报缺少 librknnrt 或 librga | 检查板端运行库、开发头文件及搜索路径。网页构建成功不代表 NPU 环境就绪 |

<a id="upgrade"></a>
## 更新、隐私与开发资料

**原版 RC9 及更早系统只更新应用后，HDMI IN 仍限 256 B。需要完整复刻 384 B 或 512 B 时，请用备用卡烧录 RC11 完整镜像。**

- RC3 至 RC10 的 beta 用户可直接在线更新应用。模型、规则和网络等长期设置保留，更新或重启可能清空临时数据。在「网络与系统 → 系统 → 软件更新」检查更新。安装前保存所需数据、暂停任务并保持供电，完成后刷新页面。
- 应用更新不改变 SSH 权限。RC4 或更早系统如需授权后完整免密 sudo，请用备用卡烧录 RC11。RC5 及后续系统无需为此重刷。
- stable 通道不变。RC1 和使用稳定通道的 RC2、v1.0.1 如要试用 RC11，请用备用卡烧录，勿自行更换更新源。新卡需重新配对和导入模型。参阅 [RC11 更新日志](docs/RC11-CHANGELOG.txt)与 [RC10 历史日志](docs/RC10-CHANGELOG.txt)。
- 客户版 SSH 默认关闭。配对成功的电脑有完整免密 sudo 权限，使用完请关闭并撤销授权。不要分享已初始化的卡、管理凭据、配对信息、完整日志或未脱敏截图。
- [自动化说明](docs/AUTOMATION.md) · [系统架构](docs/ARCHITECTURE.md) · [插件 SDK](sdk/README.md) · [场景素材](web/track/models/README.md)
- 问题反馈请发至 mtkmbox@163.com，附版本、板型、系统、复现步骤和期望结果。发送前检查邮件内容及附件。


## 源码打包与隐私

克隆仓库后，在已审核并提交改动的项目根目录运行 `bash deploy/scripts/package_release.sh --source-only`。此命令从 Git 提交树生成源码包，不会追加工作目录中的配置、缓存、编译产物或 Git 历史。任何已经提交的敏感文件仍会随包发布，请先审查。若使用现成的源码 ZIP，直接保存已校验的归档即可。

设备配有公告验签公钥时，访问管理页可能请求官方公告。检查更新或下载模型也会访问对应的外部服务，服务端可见请求来源 IP。反馈邮件由用户主动发送，手填正文按原文带入，发送前请检查隐私信息。
