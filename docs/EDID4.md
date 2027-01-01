# RC11 · Orange Pi 5 Plus 的 384 B 和 512 B EDID

**RC11 预发布版尚未实板验收，请保留原卡。** 原版 RC9 及更早系统只更新应用后，HDMI IN 仍限 256 B。需要完整复刻 384 B 或 512 B 时，请用备用卡烧录 RC11 完整镜像。

[下载 RC11 完整镜像](https://github.com/mtkmbox-mtbloody/aiyolo-ota/releases/download/opi5plus-v1.0.10-rc11/MTKMBOX-OrangePi5Plus-Bookworm-1.0.10-rc11.zip) · [校验值与更新日志](https://github.com/mtkmbox-mtbloody/MTKMBOX-AI-RK3588-RK3576-VS680-YOLO/releases/tag/opi5plus-v1.0.10-rc11) · [应用升级指南](../README.md#upgrade)

适用板型为 Orange Pi 5 Plus 4GB（RK3588），基线为 Debian 12 Server、`6.1.99-rockchip-rk3588`。RC10 在 ARM64 隔离环境的模拟接收端通过 7 种组合。RC11 沿用该驱动，真实启动、DDC 读回、热插拔和休眠恢复仍待实测。

## 256 B 限制在哪里

RC9 的 HDMI IN 驱动内建在内核中。香橙派的 [6.1 厂商实现](https://github.com/orangepi-xunlong/linux-orangepi/blob/f6eedab0cbe9b4be3f855661a0a7e7008812d40a/drivers/media/platform/rockchip/hdmirx/rk_hdmirx.c#L64-L65) 将每块定为 128 B，最多写 2 块，原应用也有同样的上限。只更新应用或放开表单无法改变接收端可写长度。

同为 RK3588 的 ROCK 5B 有[上游开发者的三块和四块测试记录](https://lists.infradead.org/pipermail/linux-rockchip/2025-February/055826.html)。[Linux 6.18 主线驱动](https://github.com/torvalds/linux/blob/v6.18/drivers/media/platform/synopsys/hdmirx/snps_hdmirx.c#L47-L48) 也使用 4 块。此处在原香橙派驱动上移植相关能力，保留板厂采集接口和设备树。

| HDMI OUT 读到的原件 | 旧内核或容量未知 | 配套四块驱动 |
| --- | --- | --- |
| 128 B、256 B | 完整写入 | 完整写入 |
| 384 B、512 B | 只读预览，写入前拒绝 | 完整写入并核对接收端 RAM |
| 大于 512 B | 写入前拒绝 | 写入前拒绝 |

以上均指完整、校验通过的 EDID。支持更多描述块不会增加 HDMI 收发带宽。高刷、HDR、色深、压缩及环出能否锁定，仍要针对实际信号验证。

## 实板验收方法

1. 关机并保留当前系统卡。用备用卡烧录 RC11 完整镜像，写入会覆盖所选卡。启动分区有 `MTKMBOX-EDID4.txt`，应用版本为 `1.0.10-rc11`。旧卡也能在线更新至同一应用版本，因此请以硬件页报告的容量为准。
2. 首次接线先不接 HDMI IN，将一台真实显示器接 HDMI OUT。盒子启动并完成本地初始化后，打开「硬件 → HDMI 输入 → 显示器信息（EDID）」。
3. 要验证 384 B 的显示器，应看到 OUT 原件 384 B（3 块）、IN 上限 512 B（4 块）。系统可能已自动首绑，已核验时无需重复写入。其余情况按网页提示完成首次绑定。只读采集不更改生效版本，换屏需显式开启手动覆写并确认本页候选。
4. 核对实际回读与原件均为 384 B，摘要一致且采集已放行。512 B 屏按 4 块核对。重启后再次检查本次回读和绑定版本。若仍显示 256 B 上限，先检查启动内核、视频节点和测试卡。不要通过命令行强行增大块数，也不要手工截断原件。
5. 用同一个电脑视频输出口分别直连显示器和连接盒子 HDMI IN。让系统重新枚举后，比对电脑侧两份 EDID。需要同时看画面时，保留另一路显示输出，或使用已验证的显示方式。软件环出默认关闭。
6. 若长 EDID 读回不全或出现黑屏，记录网页的容量、错误和信号状态。首次失败时可显式恢复有效的原厂备份。换屏失败时系统尝试恢复上个已确认版本，无法证明恢复成功就暂停采集。也可以关机换回原卡。请勿删除绑定目录。

### Windows 电脑的只读核对

在源电脑本机打开 PowerShell，进入脚本所在目录。下载 [Check-EDID.ps1 源文件](https://raw.githubusercontent.com/mtkmbox-mtbloody/MTKMBOX-AI-RK3588-RK3576-VS680-YOLO/opi5plus-v1.0.10-rc11/scripts/pc/Check-EDID.ps1)，在本机查看脚本后运行 可查看一次读数，使用下列命令可按提示对照两次读数。

```powershell
.\Check-EDID.ps1 -Compare
```

工具只调用本机 [WMI 显示器描述方法](https://learn.microsoft.com/en-us/windows/win32/wmicoreprov/wmigetmonitorraweedidv1block-wmimonitordescriptormethods)，连续读取两次，检查每个块的校验和及整份 SHA-256，再逐字节对比。多屏时请根据显示器名称、长度和接线选择相应输出。读取失败、数据不稳定或少块时不会给出通过结论。它不连接盒子，不上传数据，不保存 EDID。自行导出二进制文件后，也可用 `-FileA .\direct.bin -FileB .\box.bin` 离线比对。不要公开包含显示器序列号的原始文件。

Windows 可能缓存显示器信息或使用供应商覆盖数据。相同的系统读数只能说明两次枚举结果相同。若需验证实际 DDC 总线读取，需在源端进行独立读回或使用 HDMI 分析仪。不要将能点亮屏幕、分辨率相同或应用回读一致单独作为电脑取得完整四块的证明。

## 实现与回退

- [内核补丁](../deploy/kernel/0001-rk3588-hdmirx-edid-4-blocks.patch) 将缓存和上限改为 4 块，两套内置 EDID 仍按原始 256 B 写入。拒绝无效请求发生在关闭中断、切换 HPD 和写寄存器之前。长写入完成后直接比较接收端 EDID RAM，读回不一致时不发布新缓存，保持 HPD 低电平，保留上次可恢复的数据。休眠唤醒和软复位重放上次有效长度，并防止已排队的热插拔任务提前拉高 HPD。
- 只读属性 `/sys/class/video4linux/videoN/edid_max_blocks` 对应正在使用的 HDMI IN 节点。应用只信任该节点明确报告的容量，缺失、格式错误或未知值按 2 块保护。[V4L2 G_EDID](https://docs.kernel.org/userspace-api/media/v4l/vidioc-g-edid.html) 查询到的块数代表当前内容长度。应用不会试写以猜测容量。
- 写前复核 OUT 原件与只读候选、接收端容量和回滚所需长度。写后用整份内容比较，校验重启记录和实际版本。支持首个 CTA 中的 HDMI Forum 扩展数量覆盖块 HF-EEODB。旧内核采集时超限的候选，在升级后需重新采集。
- 旧内核若不能恢复已有长绑定，会保留磁盘内容并停止自动覆写。恢复配套内核后再启动，或显式恢复可容纳的原厂备份。兼容裁剪不会替代真实首绑。
- RC10 与 RC11 完整镜像均包含配套内核、模块和启动内存盘。beta 应用 OTA 更新控制服务、视觉服务、助手和网页，保留原系统内核、模型、配置及 SSH 权限。stable 通道保持不变。

## 本地重建与测试

在全新的 ARM64 Debian 12 构建环境中准备 GCC/G++ 11、make、binutils、git、bc、flex、bison、libssl-dev、libelf-dev、dwarves、device-tree-compiler、python3、patch、rsync、kmod、cpio、lz4、zstd 和 xz-utils。

1. RC11 沿用 RC10 的内核、模块和设备树。下载[同一份内核源码归档](https://github.com/mtkmbox-mtbloody/MTKMBOX-AI-RK3588-RK3576-VS680-YOLO/releases/download/opi5plus-v1.0.9-rc10/linux-orangepi-f6eedab0cbe9.tar.gz)。该文件与[板厂原始源码](https://codeload.github.com/orangepi-xunlong/linux-orangepi/tar.gz/f6eedab0cbe9b4be3f855661a0a7e7008812d40a)逐字节一致，SHA-256 为 `c733dc2ac454cfd19e8918ed059242c094ab587541b10fe2b0067e4e7e168191`。
2. 下载并解压[RC11 应用源码与补丁](https://github.com/mtkmbox-mtbloody/MTKMBOX-AI-RK3588-RK3576-VS680-YOLO/archive/refs/tags/opi5plus-v1.0.10-rc11.zip)。进入仓库根目录，把上一步的归档放到该目录。原厂内核配置随项目提供，详见 [config-6.1.99-rockchip-rk3588](../deploy/kernel/config-6.1.99-rockchip-rk3588)。构建脚本会自动应用补丁。

以普通用户执行。第三个参数须为尚未创建的新目录。脚本校验输入和补丁结果、工具版本引起的配置差异、内核版本、模块与依赖。它不操作设备，不改当前系统启动文件。

```sh
JOBS=4 bash deploy/kernel/build-edid4.sh linux-orangepi-f6eedab0cbe9.tar.gz deploy/kernel/config-6.1.99-rockchip-rk3588 edid4-build
python3 tests/edid_driver/run.py edid4-build/src/drivers/media/platform/rockchip/hdmirx/rk_hdmirx.c
python3 -B -m unittest tests.test_edid_long tests.test_edid_cloner -v
node tests/test_web_edid_capacity.mjs
```

最后一项需要已安装网页依赖和支持直接加载 TypeScript 的 Node.js 环境。寄存器测试默认启用 ASan 和 UBSan，需要本机编译器及相应运行库。

脚本输出在 `edid4-build/out`。不能只替换内核文件。装入测试镜像时同时替换匹配的模块目录、内核配置和 System.map。按原启动内存盘中的模块清单更新全部 56 个模块及依赖索引，重新打包 initrd 和带 U-Boot 头的 uInitrd，保留原启动区、设备树、根分区标识及 hdmirx overlay。应用侧配套更新控制服务、视觉服务、编译后的助手和网页。重新生成工厂文件校验清单，检查文件系统和隔离首次启动，再用备用卡验证。
