# AIyolo M0 上板验证与 Bring-up 手册（Orange Pi 5 Plus 4GB / RK3588）

> **当前状态声明**：RC11 尚未在香橙派 5 Plus 4GB 上完成实板验收。本文档所有实板栏位均标记为**待实板填写/未验证**，不得将开发机离线模拟结果填入实板结论。

## 1. 目标系统与基线信息记录表（上板后第一步填写）

- **推荐系统**：Orange Pi 5 Plus 官方 **Ubuntu 22.04 / Debian 12 Server（无桌面，Rockchip BSP 6.1/5.10 内核，勿用主线内核以免缺失 `rk_hdmirx` / `rknpu` / `rga` 驱动）**。
- **内存建议**：**4GB RAM** 常态运行占用 <400 MB；板端网页可直接导入 `.rknn` 或转换 `.onnx`，`.pt` 模型受 4GB 内存保护请先在电脑导出 `.onnx`。
- **无线提示**：香橙派 5 Plus 无板载 Wi-Fi，如需在网页配置家中 Wi-Fi 拔线使用，请加装 M.2 E-Key Wi-Fi 卡（AP6275P/AX210）或 Linux 免驱 USB Wi-Fi 网卡。

| 项目 | 待记录内容 | 实板值（待填） |
| --- | --- | --- |
| 板卡修订 / 内存容量 | Silkscreen / PCB 版本、RAM 4GB 核对 | 未验证 |
| 散热方式 | 被动散热片 / 主动风扇 / 机壳 | 未验证 |
| 启动介质 | eMMC / TF / NVMe | 未验证 |
| 系统镜像名称与 SHA256 | 无桌面 Server 镜像（Rockchip BSP 内核） | 未验证 |
| 内核版本 | `uname -a` | 未验证 |
| 实际 DTB / 覆盖配置 | `/boot/orangepiEnv.txt` / `/boot/extlinux/extlinux.conf` | 未验证 |
| HDMI RX 节点与驱动 | 按能力发现（不假设 `/dev/video0`） | 未验证 |
| RGA 驱动与 `librga` 版本 | `/sys/kernel/debug/rkrga/driver_version` | 未验证 |
| RKNPU 驱动与 `librknnrt` 版本 | `/sys/kernel/debug/rknpu/version` | 未验证 |
| 外接 mtkmbox CH343 串口 | `/dev/ttyACM*`（VID `1a86`，PID `55d3/55d4`） | 未验证 |
| 无线网卡（可选） | `nmcli device status` 中的 `wifi` 设备 | 未验证 |

## 2. 严格只读探测与备份命令（上板后直接复制执行）

```bash
# 1. 在修改任何启动配置之前，先跑只读全量探测
# 在本项目根目录执行
bash scripts/m0/probe_board.sh ./var/m0_baseline
cat ./var/m0_baseline/probe_summary.md

# 2. 核查 HDMI RX 节点与连续取帧（按能力发现，不写死 /dev/video0）
python3 scripts/m0/probe_hdmi_rx.py --mode board --frames 300 --expected-fps 60 --output ./var/m0_baseline/hdmi_probe.json

# 3. 备份启动配置（如果要启用 rk3588-hdmirx overlay，必须先备份！）
sudo bash scripts/m0/backup_boot_config.sh backup

# 4. 探测外接 MT血手透传盒子 CH343 串口（只读枚举与实时事件流检查）
python3 scripts/m0/mtkmbox_serial_probe.py --mode list
python3 scripts/m0/mtkmbox_serial_probe.py --mode monitor --baud 115200
```

### 启动配置修改后的回滚方法

```bash
sudo bash scripts/m0/backup_boot_config.sh list
read -r -p "输入上方列出的备份子目录完整路径 " backup_dir
sudo bash scripts/m0/backup_boot_config.sh diff "${backup_dir:?未选择备份目录}"
```

确认差异和恢复途径后，仅在需要回滚时在同一终端执行以下命令。恢复成功后才会重启。

```bash
sudo bash scripts/m0/backup_boot_config.sh restore "${backup_dir:?未选择备份目录}" && sudo reboot
```

## 3. 分项实板验证清单

### 3.1 HDMI IN 采集与 DMA-BUF 零拷贝
- 信号源输出 **1920 × 1080 @ 60 Hz 或 59.94 Hz** 接入板载唯一的 **HDMI IN**（独立采集测试时两个 **HDMI OUT** 留空）。首次绑定须先留空 IN，接显示器完成 EDID 核验。测试软件环出请改按下节接线。
- 运行 `scripts/m0/probe_hdmi_rx.py --mode board --frames 1800 --expected-fps 60`。
- 记录：像素格式（NV12/NV16/BGR3）、行跨度 `bytes_per_line`（确认 RGA `wstride` 对齐无斜切）、驱动丢帧、拔插恢复耗时、`720p60` 切换重连。

#### 3.1.1 可选的 HDMI 软件环出验证

RC11 沿用 RC9 的实验性 HDMI 软件环出，默认关闭。请按[四块 EDID 验收方法](EDID4.md)区分原件、驱动上限和实际回读。自行编译时需启用相应支持。按[环出指南](HDMI_LOOPOUT.md)核对构建选项、单屏接线和 DRM/KMS 权限。测试时由视觉服务独占采集，勿并行运行上面的取帧探测。

1. 留空 HDMI IN，将单屏接到一个 HDMI OUT。EDID 核验通过后保持接线，再接入电脑的 HDMI 输出。确认默认开关关闭，手动开启时记录采集重开与恢复情况。
2. 从 1080p60 开始，分别记录输入信号、输出时序、实际环出 FPS、采集丢帧和环出丢帧。检查暂停检测、缩小检测区域和关闭网页预览后，屏幕仍为无叠框的整幅视频。
3. 测试拔插恢复、换屏保护、色条、黑白阶和长期运行。换屏前先关闭环出，确认输出停止后再换线并核验新屏。用直连画面同步对照测量额外时延。高刷新率、颜色和时延均待实板验收。最后关闭环出，确认无头采集仍可用。

### 3.2 RKNN NPU 推理（单核稳态 vs 2–3 核并发池）
1. 在网页「模型」页直接上传 `.rknn` 或 `.onnx`（若转 INT8，可直接在网页上传校准图 `.zip`），并用「单张静态测试图验证」先确认色序和输入尺寸。
2. 全新安装识别到 RK3588 后，在「检测 → 采集与性能」确认默认 3 线程并发、丢弃过期旧帧和推理不限帧。已有配置应保持不变。加载模型后核对实际线程及绑核状态。对同一场景分别测试 1、2、3 线程，比较帧率、板内延迟、P95 抖动和温度。手动保存后重启，检查选择仍保留。
3. 同一张样图比对 PC 浮点参考结果与板端 NPU 输出：
   ```bash
   python3 scripts/m0/rknn_model_check.py compare --ref ref.json --npu npu.json --gt gt.json --classes person target
   ```
4. 观察 `/sys/kernel/debug/rknpu/load` 确认 NPU 核负载与预期核心掩码一致。

### 3.3 外接 MT血手透传盒子（CH343 串口监控）
1. 通过 CH343 串口线连接外接 `mtkmbox`（8K 第三代 / 第四代 / 1K 串口版）到香橙派 USB-A 口。
2. 验证 `aiyolo-mtkmbox --mode probe` 自动识别 `1a86:55d3/55d4` 串口，`km.version()` + `km.echo(0)` + `km.buttons(1)` 稳定上报 10B 字节流（含 `0x0A`/`0x0D` 组合按键掩码与快速短按释放不卡键）。
3. 确认停止 `aiyolo-vision` 或断开局域网时，`aiyolo-mtkmbox` 独立持续运行；拔插 CH343 串口线后 2 秒内自动重连恢复。
4. *注：原板载 USB-C OTG 鼠标兼容性透传方案已按需求取消归档，不再作为必测项。*

### 3.4 开机自启、固定网址、Wi-Fi、增量 OTA 与安全反馈验证
1. 执行 `sudo AIYOLO_AUTO_APT=1 bash deploy/scripts/install_board.sh .` 并重启开发板。
2. 在可信局域网用电脑或手机打开新装默认地址 `http://mtbox.local` 或设备实际地址，完成首次实体配对并登录，在「网络与系统」点击**「运行一键自检」**确认全部红绿灯状态。
3. 连接家中 Wi-Fi 后拔掉网线并重启，验证仍可通过实际主机名或新分配的 IP 登录。
4. 使用 `ota_updater.py keygen` + `publish --sign-key` 发布一份带 Ed25519 签名的增量包，验证网页手动检查更新（ETag 304）、升级、服务安全顺序重启与一键回滚。
5. 在「问题反馈」页提交一条正常工单与一条测试注入字符串，验证清洗/隔离与一键复制工单。

## 4. 实板问题记录与决策表（待实板填写）

| 日期 | 现象 | 归因层级（接线 / DT / 驱动 / 模型 / 应用） | 证据路径 | 下一步决策 |
| --- | --- | --- | --- | --- |
| — | 尚未上板 | — | — | 待取得 Orange Pi 5 Plus 4GB 实板后执行第 2 节基线采集 |
