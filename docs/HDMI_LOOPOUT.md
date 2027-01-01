<!--
SPDX-License-Identifier: CPAL-1.0
The contents of this file are subject to the Common Public Attribution License Version 1.0 (the
“License”); you may not use this file except in compliance with the License. You may obtain a copy
of the License at https://opensource.org/license/cpal-1-0. The License is based on the Mozilla
Public License Version 1.1 but Sections 14 and 15 have been added to cover use of software over a
computer network and provide for limited attribution for the Original Developer. In addition,
Exhibit A has been modified to be consistent with Exhibit B.
Software distributed under the License is distributed on an “AS IS” basis, WITHOUT WARRANTY OF ANY
KIND, either express or implied. See the License for the specific language governing rights and
limitations under the License.
The Original Code is the original software of the MTKMBOX AIyolo edge computing system.
The Initial Developer and Original Developer is MT血手哥 (MTKMBOX).
Portions created by the Initial Developer are Copyright (c) MT血手哥. All Rights Reserved.
-->

# HDMI 软件环出（实验性）

[返回安装指南](../README.md) · [板端验收](BRINGUP.md)

RC11 完整镜像和 beta 应用均沿用 RC9 的实验性 HDMI 软件环出，默认关闭。RC3 至 RC10 的 beta 用户可按[升级说明](../README.md#upgrade)在线更新应用。原版 RC9 及更早系统只更新应用后，HDMI IN 仍限 256 B。需要完整复刻 384 B 或 512 B 时，请用备用卡烧录 RC11 完整镜像。 参阅[显示器信息核对方法](EDID4.md)。RC11 尚未实板验收。

参考环境为 Orange Pi 5 Plus（RK3588）和无桌面 Linux。其他开发板需另行核对 HDMI 采集、显示驱动、设备树和权限。

电脑的 HDMI 输出接开发板 **HDMI IN**，开发板的一个 **HDMI OUT** 接一台显示器。屏幕显示整幅视频，无检测框，检测区域和网页预览可独立调整。环出不传音频，请从电脑或其他音频设备播放声音。

## 构建支持（自行编译时阅读）

使用 RC9、RC10、RC11 镜像或对应版本的官方应用时，可直接跳至[首次接线和启用](#connect)。

按 [README 的板端构建步骤](../README.md#build)准备环境并配套更新网页、管理服务和视觉服务。视觉服务的 CMake 选项如下。

| 参数 | 构建行为 |
| --- | --- |
| `-DAIYOLO_WITH_HDMI_LOOPOUT=AUTO` | 默认自动探测。缺少支持时仍可构建无环出版本。 |
| `-DAIYOLO_WITH_HDMI_LOOPOUT=ON` | 强制构建 Linux DRM/KMS 支持，缺少所需头文件时配置失败。 |
| `-DAIYOLO_WITH_HDMI_LOOPOUT=OFF` | 不编译环出后端，保留原有无头运行方式。 |

Debian 系构建环境可通过 `libdrm-dev` 提供所需头文件。该开发包仅在构建时需要。运行时仍需可用的 DRM/KMS 驱动、显示接口和服务访问权限。无需安装桌面。构建为 `ON` 后仍需手动开启输出。

<a id="connect"></a>
## 首次接线和启用

1. 准备同一可信局域网内的手机或另一台电脑，完成管理页配对和登录。先留空 **HDMI IN**，只在板上一个 **HDMI OUT** 接一台显示器。
2. 打开「硬件 → HDMI 输入」，按提示绑定显示器并等待 EDID 回读核验通过、允许采集。已核验同一台屏幕时无需重新写入。
3. **保持显示器接在板上**，将电脑 HDMI 输出接到板上 **HDMI IN**。确认输入锁定，开启「HDMI 软件环出」。切换会短暂重开采集。此接法无需电脑复制显示。
4. 等待网页显示「正在输出」，再核对实际画面、接口、输出模式和环出帧率。保存开关只表示配置已写入。系统启动、更新、断电或切换时序期间，画面可能中断。

**换屏前先关闭环出**，确认原画已经停止输出后再换线。系统定期检查连接状态，拔插后可能短暂继续送帧。更换显示器后请按原流程核验新的 EDID。

**恢复普通接法**　关闭环出，把显示器接回电脑，电脑另一路输出接板上 HDMI IN，在电脑上选择复制显示。不使用环出时可继续无头运行。

## 排查无画面或掉帧

| 现象 | 检查方法 |
| --- | --- |
| 等待核验或输入 | 检查 EDID 回读与采集放行状态，再确认电脑输出逐行信号。切换环出不会重写 EDID。 |
| 等待显示器或绑定不符 | 只连接已核验的单台显示器。换屏按原流程确认新的 EDID。 |
| 时序不匹配 | 查看电脑的活动信号模式，选择显示器和采集端都支持的逐行分辨率。优先从 1080p60 开始。 |
| 显示接口或权限异常 | 检查桌面占用和视觉服务对 DRM 主节点的访问权限。保留服务用户和权限限制。 |
| 缓冲不足 | 降低输入分辨率或释放其他负载，再关闭并重新开启环出。 |
| 版本不支持 | 检查三个组件是否配套，以及构建时是否启用 DRM 后端。模拟服务无法驱动显示器。 |

输出选取同分辨率、最接近输入刷新率的逐行模式。缺少匹配模式时不会拉伸。支持时优先通过 DMA-BUF 零拷贝显示，无法直接显示时尝试 RGA 或 CPU 转换。显示线程优先处理最新帧，负载高时可能跳帧。

**输出 Hz** 表示显示时序，**环出 FPS** 按完成的显示提交统计。环出丢帧与采集驱动丢帧分开统计。推理 FPS 和网页预览 FPS 均不能用来推算显示延迟。额外时延、高刷新率和颜色表现尚待实板验收。
