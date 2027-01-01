// SPDX-License-Identifier: CPAL-1.0
// The contents of this file are subject to the Common Public Attribution License Version 1.0 (the
// “License”); you may not use this file except in compliance with the License. You may obtain a copy
// of the License at https://opensource.org/license/cpal-1-0. The License is based on the Mozilla
// Public License Version 1.1 but Sections 14 and 15 have been added to cover use of software over a
// computer network and provide for limited attribution for the Original Developer. In addition,
// Exhibit A has been modified to be consistent with Exhibit B.
// Software distributed under the License is distributed on an “AS IS” basis, WITHOUT WARRANTY OF ANY
// KIND, either express or implied. See the License for the specific language governing rights and
// limitations under the License.
// The Original Code is the original software of the MTKMBOX AIyolo edge computing system.
// The Initial Developer and Original Developer is MT血手哥 (MTKMBOX).
// Portions created by the Initial Developer are Copyright (c) MT血手哥. All Rights Reserved.

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <cerrno>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

#include "aiyolo/vision/capture_backend.hpp"
#include "aiyolo/vision/coord_mapper.hpp"
#include "aiyolo/vision/edid_helper.hpp"
#include "aiyolo/vision/edid_state.hpp"
#include "aiyolo/vision/inference_pool.hpp"
#include "aiyolo/vision/ipc_server.hpp"
#include "aiyolo/vision/json_lite.hpp"
#include "aiyolo/vision/latest_frame_mailbox.hpp"
#include "aiyolo/vision/model_loader.hpp"
#include "aiyolo/vision/preprocess.hpp"
#include "aiyolo/vision/roi_feedback.hpp"
#include "aiyolo/vision/tracker.hpp"
#include "aiyolo/vision/yolov8_decoder.hpp"

int main() {
    using namespace aiyolo::vision;

    // Packed RGB HDMI capture: preserve channel order, row padding and ROI bounds.
    for (const auto format : {PixelFormat::BGR3, PixelFormat::RGB3}) {
        VideoFrame f;
        f.format = format;
        f.width = 36; f.height = 24; f.bytes_per_line = 112;
        auto plane = std::make_shared<std::vector<std::uint8_t>>(112 * 24);
        for (std::size_t i = 0; i < plane->size(); ++i) (*plane)[i] = (i * 31) % 251;
        f.mapped_plane = std::shared_ptr<const std::uint8_t>(plane, plane->data());
        f.mapped_bytes = plane->size();
        f.has_dmabuf_lease = true;
        f.buffer_lease = std::make_shared<int>(1);
        const RoiRect crop{3, 5, 20, 14};
        std::vector<std::uint8_t> rgb;
        int w, h;
        for (int limit : {32, 12}) {
            assert(render_preview_roi_rgb24(f, crop, limit, limit, w, h, rgb));
            assert(w == (limit == 32 ? 20 : 12));
            for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
                const int sx = crop.x + (2*x+1)*crop.width/(2*w);
                const int sy = crop.y + (2*y+1)*crop.height/(2*h);
                const int i = sy * 112 + 3*sx, j = 3*(y*w+x);
                assert(rgb[j] == (*plane)[i+(format==PixelFormat::BGR3 ? 2 : 0)]);
                assert(rgb[j+1] == (*plane)[i+1]);
                assert(rgb[j+2] == (*plane)[i+(format==PixelFormat::BGR3 ? 0 : 2)]);
            }
        }
        f.mapped_bytes -= 5;
        assert(!render_preview_roi_rgb24(f, crop, 32, 32, w, h, rgb));
        f.buffer_lease.reset();
        assert(f.cpu_pixels().empty());
    }

    // Leased, padded NV12 must match the owned copy for every CPU consumer.
    {
        VideoFrame owned;
        owned.width = 32;
        owned.height = 24;
        owned.bytes_per_line = 40;
        owned.format = PixelFormat::NV12;
        owned.data.resize(40 * 36);
        for (std::size_t i = 0; i < owned.data.size(); ++i) owned.data[i] = (i * 31) % 251;
        VideoFrame mapped = owned;
        auto plane = std::make_shared<std::vector<std::uint8_t>>(std::move(mapped.data));
        mapped.data.clear();
        mapped.mapped_plane = std::shared_ptr<const std::uint8_t>(plane, plane->data());
        mapped.mapped_bytes = plane->size();
        plane.reset();
        assert(mapped.cpu_pixels().empty());
        mapped.has_dmabuf_lease = true;
        mapped.buffer_lease = std::make_shared<int>(1);
        GmcLumaGrid a, b;
        assert(build_gmc_luma_grid(owned, a) && build_gmc_luma_grid(mapped, b));
        assert(a.luma == b.luma);
        DetectionBox box{};
        box.x1 = 3; box.y1 = 2; box.x2 = 27; box.y2 = 22;
        auto feature = extract_hsv_appearance_feat(owned, box);
        assert(!feature.empty() && feature == extract_hsv_appearance_feat(mapped, box));
        int w, h;
        std::vector<std::uint8_t> ref, actual;
        const RoiRect crop{6, 4, 20, 16};
        assert(render_preview_roi_rgb24(owned, crop, 32, 24, w, h, ref));
        assert(render_preview_roi_rgb24(mapped, crop, 32, 24, w, h, actual));
        assert(ref == actual);
        mapped.mapped_bytes--;
        assert(!render_preview_roi_rgb24(mapped, crop, 32, 24, w, h, actual));
        mapped.buffer_lease.reset();
        assert(mapped.cpu_pixels().empty());
    }

    {
        RoiFeedback feedback;
        VideoFrame video;
        video.width = 64; video.height = 64;
        video.format = PixelFormat::RGB3;
        video.data.resize(64 * 64 * 3);
        const RoiRect crop{16, 16, 32, 32};
        auto next = [&] { ++video.monotonic_ts_ns; return feedback.update(video, crop); };
        assert(next() == 0);
        video.data[0] = 255; // outside crop
        assert(next() == 0);
        const int start = (16 * 64 + 16) * 3;
        video.data[start] = 255; // isolated noise
        assert(next() == 0);
        std::fill_n(video.data.begin() + start, 12, 255);
        assert(next() == 4);
        assert(next() == 4); // no additional change
        feedback.reset();
        assert(next() == 0);
        std::fill(video.data.begin(), video.data.end(), 0);
        assert(next() == 7);
        ++video.monotonic_ts_ns;
        assert(feedback.update(video, {0, 0, 32, 32}) == 0);
    }

    // 1. ROI + Letterbox 坐标映射往返测试
    RoiConfig roi_cfg{false, 0.25, 0.2, 0.5, 0.5};
    const auto roi = compute_roi_px(1920, 1080, roi_cfg);
    assert(roi.x == 480 && roi.y == 216 && roi.width == 960 && roi.height == 540);
    const auto lb = compute_letterbox(roi.width, roi.height, 640, 640);
    const auto [mx, my] = map_source_to_model(960.0, 486.0, roi, lb);
    const auto mapped = map_box_model_to_source(mx - 40.0, my - 20.0, mx + 40.0, my + 20.0, roi, lb, 1920, 1080);
    assert(mapped.has_value());
    const auto [x1, y1, x2, y2] = *mapped;
    assert(std::fabs((x1 + x2) * 0.5F - 960.0F) < 0.5F);
    assert(std::fabs((y1 + y2) * 0.5F - 486.0F) < 0.5F);

    // 2. CPU 参考预处理（RGB3 -> BGR Letterbox）
    VideoFrame vf;
    vf.width = 4;
    vf.height = 2;
    vf.bytes_per_line = 12;
    vf.format = PixelFormat::RGB3;
    vf.data.assign(4 * 2 * 3, 0);
    for (int i = 0; i < 8; ++i) {
        vf.data[static_cast<std::size_t>(i * 3)] = 255;
    }
    PreprocessedImage prep;
    std::string err;
    assert(preprocess_cpu_reference(vf, RoiConfig{true}, 4, 4, "BGR", prep, err));
    assert(prep.hwc_u8[0] == 114 && prep.hwc_u8[1] == 114 && prep.hwc_u8[2] == 114);
    const std::size_t mid = (2U * 4U + 1U) * 3U;
    assert(prep.hwc_u8[mid] == 0 && prep.hwc_u8[mid + 1] == 0 && prep.hwc_u8[mid + 2] == 255);

    // 3. LatestFrameMailbox 只保留最新帧并准确统计覆盖计数
    LatestFrameMailbox<int> mbox;
    mbox.publish(1);
    mbox.publish(2);
    mbox.publish(3);
    assert(mbox.overwritten_count() == 2);
    const auto got = mbox.wait_take();
    assert(got.has_value() && *got == 3);

    // 4. YOLOv8 flat 解码与 NMS（含 R17 补边负例验证：960x540 -> 640x360 上下各补 140px，有效区 y∈[140,500]）
    const std::vector<std::string> classes = {"person", "target"};
    // 4a. 补边负例：第三框 (100,100,40,40) 落在顶部补边 y∈[80,120]，必须被 coord_mapper 严格丢弃
    const std::vector<float> flat_with_padding = {
        320.0F, 320.0F, 80.0F, 80.0F, 0.90F, 0.10F,
        322.0F, 320.0F, 80.0F, 80.0F, 0.80F, 0.10F,
        100.0F, 100.0F, 40.0F, 40.0F, 0.10F, 0.75F,  // 落在顶部 140px 补边区内
    };
    const auto dets_pad = decode_yolov8_flat(flat_with_padding.data(), 3, 6, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(dets_pad.size() == 1);
    assert(dets_pad[0].class_id == 0);

    // 4b. 有效区域多类别 NMS 验证：第三框位于 y=240 (y∈[220,260] ⊂ [140,500])，应正常保留
    const std::vector<float> flat = {
        320.0F, 320.0F, 80.0F, 80.0F, 0.90F, 0.10F,
        322.0F, 320.0F, 80.0F, 80.0F, 0.80F, 0.10F,
        100.0F, 240.0F, 40.0F, 40.0F, 0.10F, 0.75F,
    };
    const auto dets = decode_yolov8_flat(flat.data(), 3, 6, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(dets.size() == 2);
    assert(dets[0].class_id == 0 && dets[1].class_id == 1);

    // 5. YOLOv8 3 分支 DFL 解码 + score_sum 过滤（idx=3 即 gx=1,gy=1, stride=160 -> 中心 (240,240) 落在 16:9 有效区内）
    std::vector<float> box_t(64 * 4, -20.0F);
    for (int side = 0; side < 4; ++side) {
        box_t[static_cast<std::size_t>((side * 16 + 1) * 4 + 3)] = 20.0F;
    }
    std::vector<float> cls_t(2 * 4, 0.05F);
    cls_t[3] = 0.88F;
    std::vector<float> sum_t(4, 0.10F);
    sum_t[3] = 0.93F;
    DflBranchTensor br{box_t.data(), cls_t.data(), sum_t.data(), 2, 2, 160, 16};
    const auto dfl_dets = decode_yolov8_dfl_3branch({br}, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(dfl_dets.size() == 1);
    assert(dfl_dets[0].class_id == 0);

    // 6. DetectionFrame JSON 序列化
    DetectionFrame df;
    df.frame_id = 42;
    df.signal_generation = 2;
    df.source_width = 1920;
    df.source_height = 1080;
    df.model_id = "yolov8n";
    df.boxes = dfl_dets;
    const std::string json = serialize_detection_frame_json(df);
    assert(json.find("\"frame_id\":42") != std::string::npos);
    assert(json.find("\"signal_generation\":2") != std::string::npos);

    // 7. 原生 INT8 阈值剪枝 DFL 解码测试（idx=3 即 gx=1,gy=1, stride=160 -> 中心 (240,240)）
    std::vector<std::int8_t> box_i8(64 * 4, -80);
    for (int side = 0; side < 4; ++side) {
        box_i8[static_cast<std::size_t>((side * 16 + 2) * 4 + 3)] = 80;
    }
    std::vector<std::int8_t> cls_i8(2 * 4, -128);
    cls_i8[3] = -10;
    std::vector<std::int8_t> sum_i8(4, -128);
    sum_i8[3] = -10;
    DflBranchTensorI8 bri8{box_i8.data(), 0, 0.25F, cls_i8.data(), -128, 1.0F / 127.0F, sum_i8.data(), -128, 1.0F / 127.0F, 2, 2, 160, 16};
    const auto i8_dets = decode_yolov8_dfl_3branch_i8({bri8}, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(i8_dets.size() == 1 && i8_dets[0].class_id == 0 && i8_dets[0].score > 0.9F);

    // 7b. YOLO26 去 DFL 直接回归 INT8 与 NMS-Free 端到端解码测试
    std::vector<std::int8_t> y26_box_i8(4 * 4, 0);
    for (int side = 0; side < 4; ++side) {
        y26_box_i8[static_cast<std::size_t>(side * 4 + 3)] = 4;  // 4 * 0.25 = 1.0 cell
    }
    DflBranchTensorI8 y26_br{y26_box_i8.data(), 0, 0.25F, cls_i8.data(), -128, 1.0F / 127.0F, sum_i8.data(), -128, 1.0F / 127.0F, 2, 2, 160, 0};
    const auto y26_dets = decode_yolo26_direct_3branch_i8({y26_br}, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(y26_dets.size() == 1 && y26_dets[0].class_id == 0 && y26_dets[0].score > 0.9F);

    const std::vector<float> y26_e2e = {
        200.0F, 220.0F, 360.0F, 420.0F, 0.88F, 1.0F,
        180.0F, 200.0F, 240.0F, 280.0F, 0.12F, 0.0F,
    };
    const auto e2e_dets = decode_yolo26_end2end_xyxy(y26_e2e.data(), 2, classes, 0.25F, roi, lb, 1920, 1080);
    assert(e2e_dets.size() == 1 && e2e_dets[0].class_id == 1);

    // 7c. YOLOv5 / YOLOv7 / YOLOX 扁平 obj*cls 与 3 分支 Anchor 解码测试
    const std::vector<float> y5_flat = {
        320.0F, 320.0F, 80.0F, 80.0F, 0.90F, 0.85F, 0.10F,  // obj*cls = 0.765
        260.0F, 300.0F, 50.0F, 50.0F, 0.60F, 0.10F, 0.20F,  // obj*cls = 0.12 < 0.25
    };
    const auto y5_dets = decode_yolov5_flat(y5_flat.data(), 2, 7, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(y5_dets.size() == 1 && y5_dets[0].class_id == 0 && y5_dets[0].score > 0.76F);

    // YOLOv8 CHW 转置扁平 [4+C, N]
    const std::vector<float> y8_chw = {
        320.0F, 260.0F,  // cx
        320.0F, 300.0F,  // cy
        80.0F, 50.0F,    // w
        80.0F, 50.0F,    // h
        0.91F, 0.10F,    // cls0
        0.05F, 0.82F,    // cls1
    };
    const auto y8_chw_dets = decode_yolov8_flat_chw(y8_chw.data(), 6, 2, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(y8_chw_dets.size() == 2);

    // YOLOv5 Anchor 3-branch (1 anchor, 2x2 grid, idx=3 -> gx=1, gy=1, stride=160)
    std::vector<float> y5_anc(7 * 4, 0.0F);
    y5_anc[0 * 4 + 3] = 0.5F;  // tx=0.5 -> cx=(0.5+1)*160=240
    y5_anc[1 * 4 + 3] = 0.5F;  // ty=0.5 -> cy=(0.5+1)*160=240
    y5_anc[2 * 4 + 3] = 0.5F;  // tw=0.5 -> w=1.0*aw=80
    y5_anc[3 * 4 + 3] = 0.5F;  // th=0.5 -> h=1.0*ah=80
    y5_anc[4 * 4 + 3] = 0.90F; // obj
    y5_anc[5 * 4 + 3] = 0.10F; // cls0
    y5_anc[6 * 4 + 3] = 0.80F; // cls1 -> score=0.72
    YoloV5AnchorBranch y5_br{y5_anc.data(), 2, 2, 160, {80.0F, 80.0F}, false};
    const auto y5_anc_dets = decode_yolov5_anchor_3branch({y5_br}, classes, 0.25F, 0.45F, roi, lb, 1920, 1080);
    assert(y5_anc_dets.size() == 1 && y5_anc_dets[0].class_id == 1 && y5_anc_dets[0].score > 0.71F);

    // 8. 匈牙利全局最优分配（贪心会误配的场景）与高速同类交叉遮挡跟踪锁定不跳 ID
    const std::vector<std::vector<float>> cost_mat = {
        {0.25F, 0.28F},
        {0.29F, 0.65F},
    };
    const auto assign = solve_hungarian_assignment(cost_mat, 0.68F);
    assert(assign.size() == 2);
    float total_cost = 0.0F;
    for (const auto& [r, c] : assign) total_cost += cost_mat[r][c];
    assert(total_cost < 0.60F);  // 全局最优 (0->1:0.28, 1->0:0.29 = 0.57)，优于贪心 (0->0:0.25, 1->1:0.65 = 0.90)

    DynamicTracker tracker;
    const std::vector<float> fa = {0.95F, 0.05F, 0.0F, 0.0F};
    const std::vector<float> fb = {0.05F, 0.05F, 0.95F, 0.0F};
    const auto t0 = tracker.update({
        TrackObservation{DetectionBox{100.0F, 300.0F, 180.0F, 500.0F, 0.90F, 0, "person"}, fa},
        TrackObservation{DetectionBox{820.0F, 300.0F, 900.0F, 500.0F, 0.88F, 0, "person"}, fb},
    }, 0.033F);
    assert(t0.size() == 2);
    const std::int64_t lock_id = t0[0].track_id;
    tracker.lock_target(lock_id);
    std::vector<DetectionBox> t_last;
    for (int step = 1; step <= 16; ++step) {
        const float ax = 100.0F + static_cast<float>(step) * 42.0F;
        const float bx = 820.0F - static_cast<float>(step) * 42.0F;
        std::vector<TrackObservation> obs = {
            TrackObservation{DetectionBox{bx, 300.0F, bx + 80.0F, 500.0F, 0.87F, 0, "person"}, fb},
        };
        if (step != 8 && step != 9) {
            obs.push_back(TrackObservation{DetectionBox{ax, 300.0F, ax + 80.0F, 500.0F, 0.89F, 0, "person"}, fa});
        }
        t_last = tracker.update(obs, 0.033F);
    }
    assert(tracker.lock_status().lock_state == TargetLockState::Locked);
    bool found_right = false;
    for (const auto& b : t_last) {
        if (b.track_id == lock_id && b.x1 > 680.0F) found_right = true;
    }
    assert(found_right);

    // 9. 多核推理池零竞态与 DropStale 防乱序验证：慢旧帧 #1 晚于快新帧 #2 完成时必须被丢弃，帧号严格单调递增
    class DelayedMockBackend final : public IInferenceBackend {
        NpuCoreMode core = NpuCoreMode::Auto;
    public:
        bool load(const ModelSpec& spec, std::string&) override {
            core = spec.npu_core_mode;
            return true;
        }
        NpuCoreMode actual_core_mask() const override { return core; }
        bool core_mask_applied() const override { return true; }
        void unload() override {}
        bool infer(const VideoFrame& frame, const InferenceParams&, DetectionFrame& out, std::string& err) override {
            if (frame.frame_id == 999) {
                err = "simulated infer failure";
                return false;
            }
            if (frame.frame_id == 1 && (frame.signal_generation == 0 || frame.signal_generation == 3)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
            }
            out.frame_id = frame.frame_id;
            out.signal_generation = frame.signal_generation;
            out.model_id = "mock";
            return true;
        }
        std::string backend_name() const override { return "mock"; }
    };

    std::vector<std::uint64_t> emitted_ids;
    std::mutex emitted_mu;
    MultiCoreInferencePool pool(
        [](int) { return std::make_unique<DelayedMockBackend>(); },
        [&](DetectionFrame&& df, const VideoFrame&, std::uint64_t) {
            std::lock_guard<std::mutex> lk(emitted_mu);
            emitted_ids.push_back(df.frame_id);
        });
    ModelSpec mock_spec;
    mock_spec.id = "mock";
    mock_spec.input_width = 320;
    mock_spec.input_height = 320;
    assert(requested_core_summary(1, NpuCoreMode::Core1) == "core1");
    assert(requested_core_summary(2, NpuCoreMode::Core0) == "core0,core1");
    assert(requested_core_summary(3, NpuCoreMode::Core0) == "core0,core1,core2");
    InferencePoolConfig pcfg;
    pcfg.multi_core = true;
    pcfg.worker_threads = 3;
    assert(pcfg.ooo_policy == OutOfOrderPolicy::DropStale);
    assert(pool.start(mock_spec, pcfg, err));
    assert(pool.active_worker_count() == 3 && pool.actual_core_mask_summary() == "core0,core1,core2");
    pool.stop();
    pcfg.multi_core = false;
    mock_spec.npu_core_mode = NpuCoreMode::Core1;
    assert(pool.start(mock_spec, pcfg, err));
    assert(pool.active_worker_count() == 1 && pool.actual_core_mask_summary() == "core1");
    pool.stop();
    pcfg.multi_core = true;
    pcfg.worker_threads = 2;
    pcfg.ooo_policy = OutOfOrderPolicy::DropStale;
    assert(pool.start(mock_spec, pcfg, err, true));  // R05: 开启试跑验证
    VideoFrame f1;
    f1.frame_id = 1;
    auto lease_guard = std::make_shared<int>(42);
    f1.buffer_lease = lease_guard;
    VideoFrame f2;
    f2.frame_id = 2;
    pool.submit(f1, InferenceParams{});
    f1.buffer_lease.reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    pool.submit(f2, InferenceParams{});
    pool.wait_idle();
    // R11: 排空后全部 DMA-BUF 租约必须已归还
    assert(lease_guard.use_count() == 1);

    // 10. HDMI 拔插重连（signal_generation 递增且 frame_id 重置为 1）不应被误判为过期帧
    VideoFrame f_replug;
    f_replug.frame_id = 1;
    f_replug.signal_generation = 2;
    pool.submit(f_replug, InferenceParams{});
    pool.wait_idle();
    pool.flush_inflight();
    pool.stop();
    const auto pstats = pool.stats();
    assert(pstats.completed == 3);
    assert(pstats.stale_dropped == 1);
    assert(emitted_ids.size() == 2 && emitted_ids[0] == 2 && emitted_ids[1] == 1);

    // 11. R10 严格重排四场景回归：新一代首帧延迟 40ms 晚于第 2/3 帧完成，必须完整按序交付 1, 5, 9（不丢首帧！）
    std::vector<std::uint64_t> strict_ids;
    MultiCoreInferencePool strict_pool(
        [](int) { return std::make_unique<DelayedMockBackend>(); },
        [&](DetectionFrame&& df, const VideoFrame&, std::uint64_t) {
            std::lock_guard<std::mutex> lk(emitted_mu);
            strict_ids.push_back(df.frame_id);
        });
    InferencePoolConfig spcfg;
    spcfg.multi_core = true;
    spcfg.worker_threads = 2;
    spcfg.ooo_policy = OutOfOrderPolicy::ReorderStrict;
    assert(strict_pool.start(mock_spec, spcfg, err));
    for (std::uint64_t fid : {1ULL, 5ULL, 9ULL}) {
        VideoFrame vf_s;
        vf_s.frame_id = fid;
        vf_s.signal_generation = 3;  // fid==1 故意延迟 40ms，fid==5/9 立即完成
        strict_pool.submit(vf_s, InferenceParams{});
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    strict_pool.wait_idle();
    assert(strict_ids.size() == 3 && strict_ids[0] == 1 && strict_ids[1] == 5 && strict_ids[2] == 9);

    // 11b. R10 首帧推理失败（frame_id=999 返回 false）时，后续帧不得死等，仍正常交付且记录 last_error
    strict_ids.clear();
    for (std::uint64_t fid : {999ULL, 1005ULL}) {
        VideoFrame vf_f;
        vf_f.frame_id = fid;
        vf_f.signal_generation = 4;
        strict_pool.submit(vf_f, InferenceParams{});
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    strict_pool.wait_idle();
    assert(strict_ids.size() == 1 && strict_ids[0] == 1005);
    assert(strict_pool.stats().errors >= 1 && !strict_pool.last_error().empty());
    strict_pool.stop();

    // 12. 轻量 JSON 解析器（供板端读取 config.json / manifest.json）
    JsonValue jv;
    assert(parse_json(R"({"vision":{"inference_mode":"multi_core","worker_threads":2,"use_rga":true},"classes":["person","target"]})", jv, err));
    assert(jv.get("vision") != nullptr);
    assert(jv.get("vision")->get_string("inference_mode") == "multi_core");
    assert(jv.get("vision")->get_int("worker_threads") == 2);
    assert(jv.get("vision")->get_bool("use_rga") == true);
    assert(jv.get("classes") != nullptr && jv.get("classes")->arr_val.size() == 2);

    // 13. 固定 320x320 像素居中裁剪预设（1080p / 720p / 4K 自动重算左上角）
    RoiConfig c320;
    c320.full_frame = false;
    c320.center_px = true;
    c320.pixel_width = 320;
    c320.pixel_height = 320;
    const auto r1080 = compute_roi_px(1920, 1080, c320);
    assert(r1080.x == 800 && r1080.y == 380 && r1080.width == 320 && r1080.height == 320);
    const auto r720 = compute_roi_px(1280, 720, c320);
    assert(r720.x == 480 && r720.y == 200 && r720.width == 320 && r720.height == 320);
    const auto r4k = compute_roi_px(3840, 2160, c320);
    assert(r4k.x == 1760 && r4k.y == 920 && r4k.width == 320 && r4k.height == 320);

    // 14. R04 NV24 与 BGR3 居中 320x320 预处理 + R03 预览 RGB24 缩放测试
    VideoFrame nv24_vf;
    nv24_vf.width = 16;
    nv24_vf.height = 8;
    nv24_vf.bytes_per_line = 16;
    nv24_vf.format = PixelFormat::NV24;
    nv24_vf.data.assign(16 * 8 * 3, 128);  // Y=128, U=128, V=128 -> 中性灰
    PreprocessedImage nv24_prep;
    assert(preprocess_cpu_reference(nv24_vf, RoiConfig{true}, 8, 8, "RGB", nv24_prep, err));
    int prev_w = 0, prev_h = 0;
    std::vector<std::uint8_t> prev_rgb;
    assert(render_preview_rgb24(nv24_vf, 8, 8, prev_w, prev_h, prev_rgb));
    assert(prev_w == 8 && prev_h == 4 && prev_rgb.size() == 8U * 4U * 3U);

    // 15. R06 RKNN 张量契约正反例校验（320x320 vs 640x640、错类别数、错布局、混合量化）
    ModelSpec s320;
    s320.id = "v8n-320";
    s320.input_width = 320;
    s320.input_height = 320;
    s320.output_layout = "yolov8_dfl_3branch";
    s320.classes = {"person", "target"};
    TensorShapeInfo in320{{1, 320, 320, 3}, true, false, 0.0F, 0, 320 * 320 * 3};
    std::vector<TensorShapeInfo> outs320 = {
        {{1, 64, 40, 40}, false, true, 0.05F, 0, 64 * 40 * 40},
        {{1, 2, 40, 40}, false, true, 0.01F, -128, 2 * 40 * 40},
        {{1, 64, 20, 20}, false, true, 0.05F, 0, 64 * 20 * 20},
        {{1, 2, 20, 20}, false, true, 0.01F, -128, 2 * 20 * 20},
        {{1, 64, 10, 10}, false, true, 0.05F, 0, 64 * 10 * 10},
        {{1, 2, 10, 10}, false, true, 0.01F, -128, 2 * 10 * 10},
    };
    bool all_i8 = false;
    assert(validate_rknn_tensor_contract(s320, in320, outs320, all_i8, err));
    assert(all_i8 == true);
    // 错标 640 输入尺寸必须拒绝
    ModelSpec s640_wrong = s320;
    s640_wrong.input_width = 640;
    s640_wrong.input_height = 640;
    assert(!validate_rknn_tensor_contract(s640_wrong, in320, outs320, all_i8, err));
    // 错类别数必须拒绝
    ModelSpec s_bad_cls = s320;
    s_bad_cls.classes = {"person"};
    assert(!validate_rknn_tensor_contract(s_bad_cls, in320, outs320, all_i8, err));
    // 6 输出却标 9 输出 score_sum 布局必须拒绝
    ModelSpec s_bad_layout = s320;
    s_bad_layout.output_layout = "yolov8_dfl_3branch_score_sum";
    assert(!validate_rknn_tensor_contract(s_bad_layout, in320, outs320, all_i8, err));
    // 最后一路非 INT8 时不得全开 native INT8
    auto outs_mixed = outs320;
    outs_mixed[5].is_int8 = false;
    assert(validate_rknn_tensor_contract(s320, in320, outs_mixed, all_i8, err));
    assert(all_i8 == false);

    // 16. R13 GMC 亮度块匹配全局运动估计验证
    GmcLumaGrid g1, g2;
    g1.width = 32; g1.height = 24; g1.src_width = 320; g1.src_height = 240;
    g1.luma.assign(32 * 24, 20);
    g2 = g1;
    for (int y = 8; y < 14; ++y) {
        for (int x = 10; x < 16; ++x) {
            g1.luma[static_cast<std::size_t>(y * 32 + x)] = 220;
            g2.luma[static_cast<std::size_t>(y * 32 + (x + 2))] = 220;  // 整体右移 2 格 = +20px
        }
    }
    float gdx = 0.0F, gdy = 0.0F;
    assert(estimate_gmc_translation(g1, g2, gdx, gdy, 4));
    assert(std::fabs(gdx - 20.0F) < 0.5F && std::fabs(gdy) < 0.5F);

    // 17. R11/E06: StreamLeaseController 关闭生命周期测试（严禁持锁析构最后一个 shared_ptr / 关闭后禁止回调 QBUF）
    {
        StreamLeaseController ctrl;
        std::atomic<int> qbuf_calls{0};
        // 17a. 所有租约已排空后 close() 释放最后一个所有者（原 UB 复现路径）
        ctrl.open(9, [&](int fd, std::uint32_t idx) {
            assert(fd == 9 && idx == 3);
            qbuf_calls.fetch_add(1);
        });
        {
            auto l1 = ctrl.acquire(3);
            assert(l1 != nullptr);
        }
        assert(qbuf_calls.load() == 1);
        ctrl.close();  // 必须先解锁再销毁最后一个 State，绝不触发持锁析构 mutex UB

        // 17b. 租约仍在工作线程存活期间触发 close()：关闭后释放租约不得再触发 QBUF
        ctrl.open(10, [&](int, std::uint32_t) { qbuf_calls.fetch_add(1); });
        auto held_lease = ctrl.acquire(1);
        ctrl.close();
        held_lease.reset();
        assert(qbuf_calls.load() == 1);
    }

    // 18. R06: 四项严格张量契约负例（batch!=1、rank!=4、NHWC 输出轴错误、size_bytes 不足）
    {
        auto in_batch2 = in320;
        in_batch2.dims[0] = 2;
        in_batch2.size_bytes *= 2;
        assert(!validate_rknn_tensor_contract(s320, in_batch2, outs320, all_i8, err));

        auto in_rank5 = in320;
        in_rank5.dims = {1, 1, 320, 320, 3};
        assert(!validate_rknn_tensor_contract(s320, in_rank5, outs320, all_i8, err));

        auto outs_nhwc = outs320;
        outs_nhwc[0].is_nhwc = true;
        assert(!validate_rknn_tensor_contract(s320, in320, outs_nhwc, all_i8, err));

        auto outs_tiny = outs320;
        outs_tiny[0].size_bytes = 1;
        assert(!validate_rknn_tensor_contract(s320, in320, outs_tiny, all_i8, err));

        auto outs_batch2 = outs320;
        outs_batch2[0].dims[0] = 2;
        outs_batch2[0].size_bytes *= 2;
        assert(!validate_rknn_tensor_contract(s320, in320, outs_batch2, all_i8, err));
    }

    // 19. R10: 基于同步屏障的确定性乱序重排与重排缓存溢出推进测试（无 sleep 依赖）
    {
        struct BarrierState {
            std::mutex mu;
            std::condition_variable cv;
            bool first_entered = false;
            bool release_first = false;
        } bst;

        class BarrierMockBackend final : public IInferenceBackend {
        public:
            explicit BarrierMockBackend(BarrierState* b) : bst_(b) {}
            bool load(const ModelSpec&, std::string&) override { return true; }
            void unload() override {}
            bool infer(const VideoFrame& frame, const InferenceParams&, DetectionFrame& out, std::string&) override {
                if (frame.frame_id == 101) {
                    std::unique_lock<std::mutex> lk(bst_->mu);
                    bst_->first_entered = true;
                    bst_->cv.notify_all();
                    bst_->cv.wait(lk, [&]() { return bst_->release_first; });
                }
                out.frame_id = frame.frame_id;
                out.signal_generation = frame.signal_generation;
                out.model_id = "barrier";
                return true;
            }
            std::string backend_name() const override { return "barrier_mock"; }
            NpuCoreMode actual_core_mask() const override { return NpuCoreMode::Core0; }
            bool core_mask_applied() const override { return true; }

        private:
            BarrierState* bst_;
        };

        std::vector<std::uint64_t> out_ids;
        std::mutex out_mu;
        MultiCoreInferencePool bpool(
            [&](int) { return std::make_unique<BarrierMockBackend>(&bst); },
            [&](DetectionFrame&& d, const VideoFrame&, std::uint64_t) {
                std::lock_guard<std::mutex> lk(out_mu);
                out_ids.push_back(d.frame_id);
            });
        InferencePoolConfig bcfg;
        bcfg.multi_core = true;
        bcfg.worker_threads = 2;
        bcfg.ooo_policy = OutOfOrderPolicy::ReorderStrict;
        bcfg.max_reorder_buffer = 2;  // 小重排缓冲触发溢出推进验证
        assert(bpool.start(mock_spec, bcfg, err));
        assert(bpool.core_mask_applied());

        VideoFrame bf1; bf1.frame_id = 101; bf1.signal_generation = 7;
        bpool.submit(bf1, InferenceParams{});
        {
            std::unique_lock<std::mutex> lk(bst.mu);
            bst.cv.wait(lk, [&]() { return bst.first_entered; });
        }
        // 在首帧 #101 卡住期间，提交超过 max_reorder_buffer(2) 的后续帧 #102/#103/#104 验证溢出推进不死锁
        for (std::uint64_t fid : {102ULL, 103ULL, 104ULL}) {
            VideoFrame bf; bf.frame_id = fid; bf.signal_generation = 7;
            bpool.submit(bf, InferenceParams{});
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        {
            std::lock_guard<std::mutex> lk(bst.mu);
            bst.release_first = true;
            bst.cv.notify_all();
        }
        bpool.wait_idle();
        bpool.stop();
        assert(!out_ids.empty());
        for (std::size_t i = 1; i < out_ids.size(); ++i) {
            assert(out_ids[i] > out_ids[i - 1]);  // 严格单调递增，无乱序倒退
        }
    }

    // 20. R13: 跟踪内部允许低分观测续轨，同时展示结果独立执行 display_conf_threshold
    {
        TrackerConfig tcfg;
        tcfg.high_thresh = 0.45F;
        tcfg.low_thresh = 0.15F;
        DynamicTracker trk(tcfg);
        const float display_thresh = 0.40F;

        // 帧 1：高分 0.86 建立轨迹 #1 -> 展示输出包含 #1
        const auto tr1 = trk.update({TrackObservation{DetectionBox{200.0F, 200.0F, 280.0F, 360.0F, 0.86F, 0, "person"}, {1.0F, 0.0F}}}, 0.033F);
        const auto disp1 = filter_tracked_boxes_for_display(tr1, display_thresh);
        assert(disp1.size() == 1);
        const std::int64_t id1 = disp1[0].track_id;
        assert(id1 > 0);

        // 帧 2：低分 0.19（>= low_thresh 0.15，但 < display_thresh 0.40）-> 内部续轨成功，但展示过滤后必须隐藏低分框！
        const auto tr2 = trk.update({TrackObservation{DetectionBox{210.0F, 200.0F, 290.0F, 360.0F, 0.19F, 0, "person"}, {1.0F, 0.0F}}}, 0.033F);
        assert(tr2.size() == 1 && tr2[0].track_id == id1);  // 内部续轨存活
        const auto disp2 = filter_tracked_boxes_for_display(tr2, display_thresh);
        assert(disp2.empty());  // 展示层严格执行 display_conf_threshold=0.40

        // 帧 3：恢复高分 0.88 -> 必须继续保持原 track_id 不跳号，且展示层重新输出
        const auto tr3 = trk.update({TrackObservation{DetectionBox{220.0F, 200.0F, 300.0F, 360.0F, 0.88F, 0, "person"}, {1.0F, 0.0F}}}, 0.033F);
        const auto disp3 = filter_tracked_boxes_for_display(tr3, display_thresh);
        assert(disp3.size() == 1 && disp3[0].track_id == id1);
    }

    // 21. queue_wait_ms 正式 IPC JSON 序列化校验
    {
        DetectionFrame qf;
        qf.frame_id = 77;
        qf.roi_changed_ns = 1234;
        qf.timings_ms.queue_wait_ms = 2.345;
        qf.timings_ms.board_total_ms = 8.125;
        const std::string qjson = serialize_detection_frame_json(qf);
        assert(qjson.find("\"roi_changed_ns\":1234") != std::string::npos);
        assert(qjson.find("\"queue_wait_ms\":2.345") != std::string::npos);
        assert(qjson.find("\"board_total_ms\":8.125") != std::string::npos);
    }

    // 22. T03 同 ID 新旧候选与已确认版本磁盘隔离 + 真实文件 SHA256 核验回归
    {
        namespace fs = std::filesystem;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path tmp_models = fs::temp_directory_path() / ("aiyolo_t03_models_" + std::to_string(stamp));
        const fs::path mdir = tmp_models / "demo320";
        struct CleanupGuard {
            fs::path dir;
            ~CleanupGuard() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        } cleanup{tmp_models};

        fs::create_directories(mdir);
        auto write_text = [](const fs::path& p, const std::string& content) {
            fs::create_directories(p.parent_path());
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            assert(ofs.is_open());
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            ofs.close();
        };
        auto make_manifest = [](const std::string& model_file, const std::string& sha, int w, int h) -> std::string {
            return std::string("{\"id\":\"demo320\",\"model_file\":\"") + model_file +
                   "\",\"sha256\":\"" + sha +
                   "\",\"output_layout\":\"yolov8_dfl_3branch\",\"decoder_version\":\"yolov8_dfl_v1\","
                   "\"input\":{\"width\":" + std::to_string(w) + ",\"height\":" + std::to_string(h) +
                   ",\"color_order\":\"RGB\"},\"classes\":[\"person\"]}";
        };

        // 写入已确认旧版 A
        const fs::path tmp_a = mdir / "raw_a.tmp";
        const fs::path tmp_b = mdir / "raw_b.tmp";
        const std::string bytes_a(2048U, 'A');
        const std::string bytes_b(2048U, 'B');
        write_text(tmp_a, bytes_a);
        write_text(tmp_b, bytes_b);
        std::string herr;
        const std::string sha_a = sha256_file_hex_str(tmp_a.string(), herr);
        const std::string sha_b = sha256_file_hex_str(tmp_b.string(), herr);
        assert(is_valid_sha256_hex_str(sha_a) && is_valid_sha256_hex_str(sha_b) && sha_a != sha_b);
        fs::remove(tmp_a);
        fs::remove(tmp_b);

        const std::string file_a = "demo320_" + sha_a.substr(0, 12) + ".rknn";
        const std::string file_b = "demo320_" + sha_b.substr(0, 12) + ".rknn";
        write_text(mdir / file_a, bytes_a);
        const std::string man_a = make_manifest(file_a, sha_a, 320, 320);
        write_text(mdir / "confirmed_manifest.json", man_a);
        write_text(mdir / "manifest.json", man_a);

        // 停点 1：仅登记候选 B 清单、尚未上传 B 权重 -> 启动/热重载必须继续稳定加载旧版 A
        const std::string man_b = make_manifest(file_b, sha_b, 640, 640);
        write_text(mdir / "candidate_manifest.json", man_b);
        write_text(mdir / "candidates" / sha_b.substr(0, 12) / "manifest.json", man_b);
        {
            ModelSpec sp;
            std::string err;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_a, false, NpuCoreMode::Core0, true, sp, err));
            assert(sp.sha256 == sha_a && sp.input_width == 320);
            // SWITCH_MODEL 试图切至缺权重的 B 必须拒绝
            ModelSpec sp_b;
            assert(!load_verified_model_spec(tmp_models.string(), "demo320", sha_b, true, NpuCoreMode::Core0, true, sp_b, err));
        }

        // 停点 2：已上传候选 B 权重但未切换 -> 启动/热重载（含不传期望摘要的重载）仍必须加载旧版 A，绝不误载 B
        write_text(mdir / file_b, bytes_b);
        {
            ModelSpec sp;
            std::string err;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", "", false, NpuCoreMode::Core0, true, sp, err));
            assert(sp.sha256 == sha_a && sp.input_width == 320);
            // SWITCH_MODEL 显式按 B 摘要加载候选 B 则可定位到候选文件并核验通过
            ModelSpec sp_b;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_b, true, NpuCoreMode::Core0, true, sp_b, err));
            assert(sp_b.sha256 == sha_b && sp_b.input_width == 640);
        }

        // 停点 3/4：即使旧工具或异常中断污染了 manifest.json 为 B，只要 confirmed_manifest.json 仍为 A，重启/重载绝不加载 B
        write_text(mdir / "manifest.json", man_b);
        {
            ModelSpec sp;
            std::string err;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", "", false, NpuCoreMode::Core0, true, sp, err));
            assert(sp.sha256 == sha_a && sp.input_width == 320);
        }

        // 篡改 A 的权重文件 1 字节 -> 必须因真实 SHA256 不匹配而拒绝加载
        {
            std::string bad_a = bytes_a;
            bad_a[0] = 'X';
            write_text(mdir / file_a, bad_a);
            ModelSpec sp;
            std::string err;
            assert(!load_verified_model_spec(tmp_models.string(), "demo320", sha_a, false, NpuCoreMode::Core0, true, sp, err));
            assert(err.find("sha256") != std::string::npos);
            write_text(mdir / file_a, bytes_a);
        }

        // 停点 5：正式提交 confirmed_manifest.json 为 B 后，启动/热重载稳定加载 B
        write_text(mdir / "confirmed_manifest.json", man_b);
        write_text(mdir / "manifest.json", man_b);
        {
            ModelSpec sp;
            std::string err;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_b, false, NpuCoreMode::Core0, true, sp, err));
            assert(sp.sha256 == sha_b && sp.input_width == 640);
        }
    }

#ifdef __linux__
    // 23. T11 Linux 子进程组统一总时限与彻底清理回归（仅 Linux 实板/CI 执行）
    {
        namespace fs = std::filesystem;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path pid_file = fs::temp_directory_path() / ("aiyolo_t11_child_" + std::to_string(stamp) + ".pid");

        // (a) 提前关闭 stdout 后继续阻塞：必须在总时限内终止，严禁退化为无界 waitpid(0)
        {
            std::string out;
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = run_subprocess_with_pgroup_deadline_ms(
                "/bin/sh", {"-c", "exec 1>&-; sleep 5"}, out, 350);
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
            assert(rc == -2);
            assert(out.find("\"timed_out\":true") != std::string::npos);
            assert(elapsed_ms < 2200);
        }

        // (b) 派生后台孙进程（模拟卡死 v4l2-ctl）且父进程先打印输出退出：超时必须杀死整个进程组并确认孙进程已彻底消亡
        {
            std::string out;
            const std::string cmd = "sleep 20 >/dev/null 2>&1 & echo $! > '" + pid_file.string() +
                                    "'; printf '{\"ok\":true}'";
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = run_subprocess_with_pgroup_deadline_ms("/bin/sh", {"-c", cmd}, out, 400);
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
            assert(rc == -2);
            assert(elapsed_ms < 2500);
            std::ifstream pifs(pid_file);
            long gpid = 0;
            pifs >> gpid;
            assert(gpid > 1);
            const int alive = ::kill(static_cast<pid_t>(gpid), 0);
            assert(alive != 0 && errno == ESRCH);
            std::error_code ec;
            fs::remove(pid_file, ec);
        }

        // (c) 正常快速返回 JSON 保持零超时与原退出码
        {
            std::string out;
            const int rc = run_subprocess_with_pgroup_deadline_ms(
                "/bin/sh", {"-c", "printf '{\"ok\":true,\"step\":\"clean\"}'"}, out, 3000);
            assert(rc == 0);
            assert(out == "{\"ok\":true,\"step\":\"clean\"}");
        }
    }
#endif

    // 24. F01 + T11 极端残存：统一 EDID 裁决器（绝不同时出现 job=failed 与 capture_allowed=true）+ 独立旧版 A 恢复核验
    {
        const std::string sha_a(64, 'a');
        const std::string sha_b(64, 'b');
        const std::string sha_c(64, 'c');

        EdidRuntimeState base_st;
        base_st.active_rev_id = "rev_a";
        base_st.gate_state = "busy_writing";

        EdidPrevVerifiedSnapshot prev_a;
        prev_a.valid = true;
        prev_a.first_boot_bound = true;
        prev_a.rev_id = "rev_a";
        prev_a.sha256 = sha_a;
        prev_a.bytes = 256;
        prev_a.node = "/dev/video0";

        EdidRequestSpec req_b;
        req_b.op = "EDID_APPLY";
        req_b.expected_sha256 = sha_b;
        req_b.expected_bytes = 256;
        req_b.require_first_boot_edid = true;

        for (const auto* op : {"EDID_APPLY", "EDID_PROVISION", "EDID_RESTORE", "ENSURE_BOOT"}) {
            auto req = req_b;
            req.op = op;
            const auto blocked = evaluate_edid_outcome(req, 8,
                R"({"ok":false,"gate_state":"capacity_exceeded","store_state":"bound","device_touched":false})",
                base_st, prev_a);
            assert(!blocked.job_ok && !blocked.next_state.capture_allowed);
            assert(blocked.next_state.gate_state == "capacity_exceeded" && blocked.next_state.bound_on_disk);
            assert(!blocked.next_state.verified_this_boot && blocked.next_state.readback_bytes == 0);
            assert(blocked.next_state.active_rev_id == "rev_a");
        }
        for (const auto bytes : {384, 512}) {
            auto req = req_b;
            req.expected_bytes = bytes;
            const std::string reply =
                R"({"ok":true,"readback_verified":true,"hardware_verified_active":true,"first_boot_bound":true,)"
                R"("active_rev_id":"long","readback_sha256":")" + sha_b +
                R"(","readback_bytes":)" + std::to_string(bytes) + "}";
            const auto d = evaluate_edid_outcome(req, 0, reply, base_st, prev_a);
            assert(d.job_ok && d.next_state.capture_allowed && d.next_state.verified_this_boot);
            assert(d.next_state.readback_bytes == static_cast<std::uint64_t>(bytes));
        }

        // (1) 预期 B 256B，假命令退出 0 却返回摘要 C 256B (wrong_hash) -> 必须 job_ok=false 且 capture_allowed=false 且不发布 wrong_hash
        {
            const std::string reply_c =
                "{\"ok\":true,\"readback_verified\":true,\"hardware_verified_active\":true,\"first_boot_bound\":true,"
                "\"active_rev_id\":\"wrong_hash\",\"readback_sha256\":\"" + sha_c + "\",\"readback_bytes\":256,\"node\":\"/dev/video0\"}";
            const auto d = evaluate_edid_outcome(req_b, 0, reply_c, base_st, prev_a);
            assert(!d.job_ok);
            assert(!d.next_state.capture_allowed);
            assert(!d.next_state.verified_this_boot);
            assert(d.next_state.gate_state == "write_failed");
            assert(d.next_state.active_rev_id != "wrong_hash");
            assert(d.next_state.readback_sha256.empty() && d.next_state.readback_bytes == 0);
        }

        // (2) 预期 B 256B，假命令退出 0 且摘要字段填 B 但长度仅 128B (wrong_length) -> 必须 job_ok=false 且 capture_allowed=false 且不发布 wrong_length
        {
            const std::string reply_128 =
                "{\"ok\":true,\"readback_verified\":true,\"hardware_verified_active\":true,\"first_boot_bound\":true,"
                "\"active_rev_id\":\"wrong_length\",\"readback_sha256\":\"" + sha_b + "\",\"readback_bytes\":128,\"node\":\"/dev/video0\"}";
            const auto d = evaluate_edid_outcome(req_b, 0, reply_128, base_st, prev_a);
            assert(!d.job_ok);
            assert(!d.next_state.capture_allowed);
            assert(!d.next_state.verified_this_boot);
            assert(d.next_state.gate_state == "write_failed");
            assert(d.next_state.active_rev_id != "wrong_length");
            assert(d.next_state.readback_sha256.empty() && d.next_state.readback_bytes == 0);
        }

        // (3) 预期 B 256B，正常返回 B 256B (matches) -> job_ok=true 且 capture_allowed=true 且发布 matches/256
        {
            const std::string reply_ok =
                "{\"ok\":true,\"readback_verified\":true,\"hardware_verified_active\":true,\"first_boot_bound\":true,"
                "\"active_rev_id\":\"matches\",\"readback_sha256\":\"" + sha_b + "\",\"readback_bytes\":256,\"node\":\"/dev/video0\"}";
            const auto d = evaluate_edid_outcome(req_b, 0, reply_ok, base_st, prev_a);
            assert(d.job_ok);
            assert(d.next_state.capture_allowed);
            assert(d.next_state.verified_this_boot);
            assert(d.next_state.gate_state == "provisioned");
            assert(d.next_state.active_rev_id == "matches");
            assert(d.next_state.readback_sha256 == sha_b && d.next_state.readback_bytes == 256);
        }

        // (4) 写 B 失败，独立验证旧 A (rev_a + sha_a + 256B) 确实已恢复 -> job_ok=false 但可按 A 继续采集；冒牌旧版则拒绝放行
        {
            const std::string reply_rb_ok =
                "{\"ok\":false,\"previous_binding_restored\":true,\"readback_verified\":true,\"hardware_verified_active\":true,"
                "\"first_boot_bound\":true,\"active_rev_id\":\"rev_a\",\"readback_sha256\":\"" + sha_a + "\",\"readback_bytes\":256,\"error\":\"write B failed\"}";
            const auto d_ok = evaluate_edid_outcome(req_b, 5, reply_rb_ok, base_st, prev_a);
            assert(!d_ok.job_ok);
            assert(d_ok.next_state.capture_allowed);
            assert(d_ok.next_state.active_rev_id == "rev_a" && d_ok.next_state.readback_sha256 == sha_a && d_ok.next_state.readback_bytes == 256);

            const std::string reply_rb_fake =
                "{\"ok\":false,\"previous_binding_restored\":true,\"readback_verified\":true,\"hardware_verified_active\":true,"
                "\"first_boot_bound\":true,\"active_rev_id\":\"rev_a\",\"readback_sha256\":\"" + sha_c + "\",\"readback_bytes\":256,\"error\":\"spoofed\"}";
            const auto d_fake = evaluate_edid_outcome(req_b, 5, reply_rb_fake, base_st, prev_a);
            assert(!d_fake.job_ok);
            assert(!d_fake.next_state.capture_allowed);
            assert(d_fake.next_state.readback_bytes == 0);
        }

        // (5) 原厂恢复凭证独立核验（缺 readback_bytes 拒绝；齐全才通过）+ T11 强杀滞留锁定写入与采集
        {
            EdidRequestSpec req_rst;
            req_rst.op = "EDID_RESTORE";
            req_rst.require_first_boot_edid = true;
            const std::string rst_no_len =
                "{\"ok\":true,\"restored_to_factory\":true,\"readback_verified\":true,\"auto_rebind_paused\":true,\"readback_sha256\":\"" + sha_a + "\"}";
            const auto d_bad = evaluate_edid_outcome(req_rst, 0, rst_no_len, base_st, prev_a);
            assert(!d_bad.job_ok && !d_bad.next_state.capture_allowed);

            const std::string rst_ok =
                "{\"ok\":true,\"restored_to_factory\":true,\"readback_verified\":true,\"auto_rebind_paused\":true,\"readback_sha256\":\"" + sha_a + "\",\"readback_bytes\":256}";
            const auto d_good = evaluate_edid_outcome(req_rst, 0, rst_ok, base_st, prev_a);
            assert(d_good.job_ok && d_good.next_state.auto_rebind_paused && !d_good.next_state.capture_allowed &&
                   d_good.next_state.gate_state == "restored_waiting_manual_rebind");

            const auto d_stuck = evaluate_edid_outcome(req_b, -3, "", base_st, prev_a, true, 42424);
            assert(!d_stuck.job_ok && d_stuck.next_state.subprocess_stuck && d_stuck.next_state.stuck_pgid == 42424 &&
                   !d_stuck.next_state.capture_allowed && d_stuck.next_state.gate_state == "subprocess_stuck_busy");
        }
    }

    // 25. F05 (提交各阶段中断恢复最后完整提交) + F06 (同权重改类别/色序/解码参数版本隔离)
    {
        namespace fs = std::filesystem;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path tmp_models = fs::temp_directory_path() / ("aiyolo_f05_f06_" + std::to_string(stamp));
        const fs::path mdir = tmp_models / "demo320";
        struct CleanupGuard {
            fs::path dir;
            ~CleanupGuard() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        } cleanup{tmp_models};

        fs::create_directories(mdir);
        auto wt = [](const fs::path& p, const std::string& content) {
            fs::create_directories(p.parent_path());
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            assert(ofs.is_open());
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        };
        auto mk_manifest = [](const std::string& file, const std::string& sha, const std::string& cls,
                              const std::string& color, int sz) -> std::string {
            return std::string("{\"schema_version\":\"1.0\",\"id\":\"demo320\",\"arch\":\"yolov8\",\"target_platform\":\"rk3588\",\"model_file\":\"") +
                   file + "\",\"sha256\":\"" + sha +
                   "\",\"output_layout\":\"yolov8_dfl_3branch\",\"decoder_version\":\"yolov8_dfl_v1\","
                   "\"input\":{\"width\":" + std::to_string(sz) + ",\"height\":" + std::to_string(sz) +
                   ",\"channels\":3,\"color_order\":\"" + color + "\",\"dtype\":\"uint8\"},\"classes\":[\"" + cls + "\"]}";
        };
        auto calc_msha = [](const std::string& jtxt) -> std::string {
            JsonValue jv;
            std::string e;
            assert(parse_json(jtxt, jv, e));
            return compute_canonical_manifest_sha256(jv);
        };

        wt(mdir / "w_a.rknn", std::string(1024U, 'A'));
        wt(mdir / "w_b.rknn", std::string(1024U, 'B'));
        std::string herr;
        const std::string sha_a = sha256_file_hex_str((mdir / "w_a.rknn").string(), herr);
        const std::string sha_b = sha256_file_hex_str((mdir / "w_b.rknn").string(), herr);

        const std::string m_a_person = mk_manifest("w_a.rknn", sha_a, "person", "RGB", 320);
        const std::string m_a_dog = mk_manifest("w_a.rknn", sha_a, "dog", "RGB", 320);
        const std::string m_a_bgr = mk_manifest("w_a.rknn", sha_a, "person", "BGR", 320);
        const std::string m_b_person = mk_manifest("w_b.rknn", sha_b, "person", "RGB", 640);

        const std::string msha_a_person = calc_msha(m_a_person);
        const std::string msha_a_dog = calc_msha(m_a_dog);
        const std::string msha_a_bgr = calc_msha(m_a_bgr);
        const std::string msha_b_person = calc_msha(m_b_person);
        assert(msha_a_person != msha_a_dog);
        assert(msha_a_person != msha_a_bgr);
        assert(msha_a_dog != msha_a_bgr);

        // 完整提交 A (revisions/<msha_a_person> + confirmed_manifest + manifest)
        wt(mdir / "revisions" / msha_a_person / "manifest.json", m_a_person);
        wt(mdir / "confirmed_manifest.json", m_a_person);
        wt(mdir / "manifest.json", m_a_person);

        // F05 中断点 1：写完 B 的 revisions + confirmed_manifest + manifest 后在更新 config.json 前崩溃 -> config 仍指 A，重启必须恢复 A！
        wt(mdir / "revisions" / msha_b_person / "manifest.json", m_b_person);
        wt(mdir / "confirmed_manifest.json", m_b_person);
        wt(mdir / "manifest.json", m_b_person);
        {
            ModelSpec sp;
            std::string err;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_a, msha_a_person, false, NpuCoreMode::Core0, true, sp, err));
            assert(sp.sha256 == sha_a && sp.manifest_sha256 == msha_a_person && sp.input_width == 320);
        }

        // F05 中断点 2：config.json 已原子更新为 B，但 confirmed_manifest + manifest 仍是 A -> 重启必须稳定加载 B！
        wt(mdir / "confirmed_manifest.json", m_a_person);
        wt(mdir / "manifest.json", m_a_person);
        {
            ModelSpec sp;
            std::string err;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_b, msha_b_person, false, NpuCoreMode::Core0, true, sp, err));
            assert(sp.sha256 == sha_b && sp.manifest_sha256 == msha_b_person && sp.input_width == 640);
        }

        // F06：相同 ID + 相同权重 sha_a，仅改类别 (person -> dog) 与改色序 (RGB -> BGR)
        wt(mdir / "candidates" / msha_a_dog / "manifest.json", m_a_dog);
        wt(mdir / "candidates" / msha_a_bgr / "manifest.json", m_a_bgr);
        wt(mdir / "candidate_manifest.json", m_a_bgr);
        {
            ModelSpec sp_dog, sp_bgr, sp_boot;
            std::string err;
            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_a, msha_a_dog, true, NpuCoreMode::Core0, true, sp_dog, err));
            assert(sp_dog.classes.size() == 1 && sp_dog.classes[0] == "dog" && sp_dog.manifest_sha256 == msha_a_dog);

            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_a, msha_a_bgr, true, NpuCoreMode::Core0, true, sp_bgr, err));
            assert(sp_bgr.color_order == "BGR" && sp_bgr.manifest_sha256 == msha_a_bgr);

            assert(load_verified_model_spec(tmp_models.string(), "demo320", sha_a, msha_a_person, false, NpuCoreMode::Core0, true, sp_boot, err));
            assert(sp_boot.classes.size() == 1 && sp_boot.classes[0] == "person" && sp_boot.color_order == "RGB");
        }
    }

#ifdef __linux__
    // 26. F01 正式 Linux Unix IPC 集成测试（真实 AF_UNIX 套接字 + 假帮助脚本 + EDID_APPLY / EDID_JOB / STATUS 三场景连测）
    {
        namespace fs = std::filesystem;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path sock_dir = fs::temp_directory_path() / ("aiy_f01_" + std::to_string(stamp % 1000000));
        fs::create_directories(sock_dir);
        const fs::path sock_path = sock_dir / "v.sock";
        const fs::path helper_sh = sock_dir / "fake_edid.sh";
        struct CleanupGuard {
            fs::path dir;
            ~CleanupGuard() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        } cleanup{sock_dir};

        const std::string sha_b(64, 'b');
        const std::string sha_c(64, 'c');
        {
            std::ofstream ofs(helper_sh, std::ios::binary | std::ios::trunc);
            ofs << "#!/bin/sh\n"
                << "case \"$1\" in\n"
                << "  wrong_hash) printf '{\"ok\":true,\"readback_verified\":true,\"hardware_verified_active\":true,\"first_boot_bound\":true,\"active_rev_id\":\"wrong_hash\",\"readback_sha256\":\""
                << sha_c << "\",\"readback_bytes\":256,\"node\":\"/dev/video0\"}' ;;\n"
                << "  wrong_length) printf '{\"ok\":true,\"readback_verified\":true,\"hardware_verified_active\":true,\"first_boot_bound\":true,\"active_rev_id\":\"wrong_length\",\"readback_sha256\":\""
                << sha_b << "\",\"readback_bytes\":128,\"node\":\"/dev/video0\"}' ;;\n"
                << "  matches) printf '{\"ok\":true,\"readback_verified\":true,\"hardware_verified_active\":true,\"first_boot_bound\":true,\"active_rev_id\":\"matches\",\"readback_sha256\":\""
                << sha_b << "\",\"readback_bytes\":256,\"node\":\"/dev/video0\"}' ;;\n"
                << "esac\n";
        }

        std::mutex mu;
        EdidRuntimeState est;
        est.capture_allowed = false;
        est.gate_state = "waiting_hdmi_out_monitor";
        std::uint64_t next_id = 1;
        std::map<std::uint64_t, std::string> job_reply;
        std::atomic<bool> stop_srv{false};

        VisionIpcServer srv(sock_path.string());
        std::string ipc_err;
        assert(srv.start(
            [&](const std::string& cmd) -> std::string {
                if (cmd == "STATUS") {
                    std::lock_guard<std::mutex> lk(mu);
                    return std::string("{\"running\":true,\"vision_instance_id\":\"vis-ipc-f01\",\"capture_allowed\":") +
                           (est.capture_allowed ? "true" : "false") +
                           ",\"edid_verified_this_boot\":" + (est.verified_this_boot ? "true" : "false") +
                           ",\"edid_gate_state\":\"" + edid_json_esc(est.gate_state) +
                           "\",\"edid_active_rev_id\":\"" + edid_json_esc(est.active_rev_id) +
                           "\",\"edid_readback_bytes\":" + std::to_string(est.readback_bytes) + "}";
                }
                if (cmd.rfind("EDID_APPLY ", 0) == 0) {
                    std::istringstream iss(cmd.substr(11));
                    std::string cid, want_sha, conn, mode;
                    int want_bytes = 0;
                    iss >> cid >> want_sha >> conn >> mode >> want_bytes;
                    const auto sub = run_subprocess_with_pgroup_deadline_ex("/bin/sh", {helper_sh.string(), cid}, 3000);
                    EdidRequestSpec rs;
                    rs.op = "EDID_APPLY";
                    rs.expected_sha256 = want_sha;
                    rs.expected_bytes = want_bytes;
                    rs.require_first_boot_edid = true;
                    EdidPrevVerifiedSnapshot no_prev;
                    std::lock_guard<std::mutex> lk(mu);
                    const auto dec = evaluate_edid_outcome(rs, sub.exit_code, sub.stdout_out, est, no_prev, sub.subprocess_still_alive, sub.stuck_pgid);
                    est = dec.next_state;
                    const std::uint64_t id = next_id++;
                    job_reply[id] =
                        std::string("{\"ok\":true,\"found\":true,\"vision_instance_id\":\"vis-ipc-f01\",\"op\":\"EDID_APPLY\",\"req_id\":") +
                        std::to_string(id) + ",\"state\":\"" + (dec.job_ok ? "completed" : "failed") +
                        "\",\"done\":true,\"exit_code\":" + std::to_string(sub.exit_code) +
                        ",\"result\":" + dec.sanitized_reply_json + "}";
                    return std::string("{\"ok\":true,\"accepted\":true,\"vision_instance_id\":\"vis-ipc-f01\",\"op\":\"EDID_APPLY\",\"req_id\":") +
                           std::to_string(id) + ",\"state\":\"queued\"}";
                }
                if (cmd.rfind("EDID_JOB ", 0) == 0) {
                    const std::uint64_t id = std::strtoull(cmd.substr(9).c_str(), nullptr, 10);
                    std::lock_guard<std::mutex> lk(mu);
                    return job_reply.count(id) ? job_reply[id] : "{\"ok\":false,\"found\":false}";
                }
                return "{\"ok\":false}";
            },
            ipc_err));

        std::thread srv_th([&]() {
            while (!stop_srv.load()) {
                srv.poll_once(20);
            }
        });

        auto query_unix = [&](const std::string& line) -> std::string {
            const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
            assert(fd >= 0);
            sockaddr_un addr{};
            addr.sun_family = AF_UNIX;
            std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
            assert(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
            const std::string req = line + "\n";
            assert(::write(fd, req.data(), req.size()) == static_cast<ssize_t>(req.size()));
            std::string resp;
            char buf[512];
            while (true) {
                const ssize_t n = ::read(fd, buf, sizeof(buf));
                if (n <= 0) break;
                resp.append(buf, static_cast<std::size_t>(n));
                if (resp.find('\n') != std::string::npos) break;
            }
            ::close(fd);
            return resp;
        };

        // 场景 1: wrong_hash (C, 256B) -> job=failed 且 STATUS capture_allowed=false 且无 wrong_hash
        const std::string acc1 = query_unix("EDID_APPLY wrong_hash " + sha_b + " - exact 256");
        assert(acc1.find("\"req_id\":1") != std::string::npos);
        const std::string job1 = query_unix("EDID_JOB 1");
        const std::string st1 = query_unix("STATUS");
        assert(job1.find("\"state\":\"failed\"") != std::string::npos);
        assert(st1.find("\"capture_allowed\":false") != std::string::npos);
        assert(st1.find("wrong_hash") == std::string::npos);

        // 场景 2: wrong_length (B, 128B) -> job=failed 且 STATUS capture_allowed=false 且无 wrong_length
        const std::string acc2 = query_unix("EDID_APPLY wrong_length " + sha_b + " - exact 256");
        assert(acc2.find("\"req_id\":2") != std::string::npos);
        const std::string job2 = query_unix("EDID_JOB 2");
        const std::string st2 = query_unix("STATUS");
        assert(job2.find("\"state\":\"failed\"") != std::string::npos);
        assert(st2.find("\"capture_allowed\":false") != std::string::npos);
        assert(st2.find("wrong_length") == std::string::npos);

        // 场景 3: matches (B, 256B) -> job=completed 且 STATUS capture_allowed=true 且 rev=matches / 256
        const std::string acc3 = query_unix("EDID_APPLY matches " + sha_b + " - exact 256");
        assert(acc3.find("\"req_id\":3") != std::string::npos);
        const std::string job3 = query_unix("EDID_JOB 3");
        const std::string st3 = query_unix("STATUS");
        assert(job3.find("\"state\":\"completed\"") != std::string::npos);
        assert(st3.find("\"capture_allowed\":true") != std::string::npos);
        assert(st3.find("\"edid_active_rev_id\":\"matches\"") != std::string::npos);
        assert(st3.find("\"edid_readback_bytes\":256") != std::string::npos);

        stop_srv.store(true);
        srv.stop();
        srv_th.join();
    }
#endif

    // 27. G05 DetectionFrame 实例/模型版本摘要序列化与整帧失效字段验证
    {
        DetectionFrame live_df;
        live_df.frame_id = 108;
        live_df.signal_generation = 4;
        live_df.monotonic_ts_ns = 987654321ULL;
        live_df.vision_instance_id = "vis-g05-inst-1";
        live_df.source_width = 1920;
        live_df.source_height = 1080;
        live_df.model_id = "demo320";
        live_df.model_sha256 = std::string(64, 'a');
        live_df.model_manifest_sha256 = std::string(64, '1');
        live_df.roi_px = RoiRect{800, 380, 320, 320};
        live_df.letterbox = LetterboxTransform{320, 320, 1.0, 0.0, 0.0};
        const std::string live_json = serialize_detection_frame_json(live_df);
        JsonValue parsed;
        std::string perr;
        assert(parse_json(live_json, parsed, perr) && parsed.is_object());
        assert(parsed.get_int("frame_id", -1) == 108);
        assert(parsed.get_string("vision_instance_id", "") == "vis-g05-inst-1");
        assert(parsed.get_string("model_id", "") == "demo320");
        assert(parsed.get_string("model_sha256", "") == std::string(64, 'a'));
        assert(parsed.get_string("model_manifest_sha256", "") == std::string(64, '1'));

        DetectionFrame inv_df;
        inv_df.frame_id = 0;
        inv_df.signal_generation = 4;
        inv_df.vision_instance_id = "vis-g05-inst-1";
        inv_df.roi_px = RoiRect{0, 0, 0, 0};
        inv_df.letterbox = LetterboxTransform{0, 0, 0.0, 0.0, 0.0};
        const std::string inv_json = serialize_detection_frame_json(inv_df);
        JsonValue inv_parsed;
        assert(parse_json(inv_json, inv_parsed, perr) && inv_parsed.is_object());
        assert(inv_parsed.get_int("frame_id", -1) == 0);
        assert(inv_parsed.get_string("model_id", "x").empty());
        assert(inv_parsed.get_string("model_sha256", "x").empty());
        assert(inv_parsed.get_string("model_manifest_sha256", "x").empty());
        const auto* inv_roi = inv_parsed.get("roi_px");
        const auto* inv_lb = inv_parsed.get("letterbox");
        assert(inv_roi && inv_roi->get_int("width", -1) == 0 && inv_roi->get_int("height", -1) == 0);
        assert(inv_lb && inv_lb->get_int("input_width", -1) == 0 && inv_lb->get_int("input_height", -1) == 0);
    }

    // 30. OPi 5 Plus RGA DMA-BUF 零拷贝格式与像素步长规划（覆盖 PC 默认 BGR3/RGB3 与 NV12/NV16 对齐护栏）
    {
        assert(is_rga_dmabuf_pixel_format(PixelFormat::NV12));
        assert(is_rga_dmabuf_pixel_format(PixelFormat::BGR3));
        assert(is_rga_dmabuf_pixel_format(PixelFormat::RGB3));
        assert(is_rga_dmabuf_pixel_format(PixelFormat::NV16));
        assert(!is_rga_dmabuf_pixel_format(PixelFormat::NV24));
        assert(!is_rga_dmabuf_pixel_format(PixelFormat::YUYV));

        RgaSourceLayout lay;
        const RoiRect center320{800, 380, 320, 320};
        // BGR3 1080p: bytes_per_line=5760 必须换算为像素步长 1920（绝不可误传 5760）
        assert(compute_rga_source_layout(PixelFormat::BGR3, 1920, 1080, 1920 * 3, center320, lay));
        assert(lay.supported && lay.wstride_px == 1920 && lay.hstride_px == 1080);
        // BGR3 带行对齐填充 (bytes_per_line = 1984 * 3)
        assert(compute_rga_source_layout(PixelFormat::BGR3, 1920, 1080, 1984 * 3, center320, lay));
        assert(lay.wstride_px == 1984 && lay.hstride_px == 1080);
        // BGR3 非 3 的倍数字节步长必须拒绝并安全回落 CPU
        assert(!compute_rga_source_layout(PixelFormat::BGR3, 1920, 1080, 1920 * 3 + 2, center320, lay));
        // RGB3 同样支持且换算像素步长
        assert(compute_rga_source_layout(PixelFormat::RGB3, 1920, 1080, 1920 * 3, center320, lay));
        assert(lay.wstride_px == 1920);
        // NV12 偶数 ROI 放行，奇数 ROI 拒绝并回落 CPU
        assert(compute_rga_source_layout(PixelFormat::NV12, 1920, 1080, 1920, center320, lay));
        assert(lay.wstride_px == 1920);
        assert(!compute_rga_source_layout(PixelFormat::NV12, 1920, 1080, 1920, RoiRect{801, 380, 320, 320}, lay));
        assert(!compute_rga_source_layout(PixelFormat::NV12, 1920, 1080, 1920, RoiRect{800, 381, 320, 320}, lay));
        assert(compute_rga_source_layout(PixelFormat::NV16, 1920, 1080, 1920, center320, lay));
        assert(!compute_rga_source_layout(PixelFormat::NV16, 1920, 1080, 1920, RoiRect{800, 381, 320, 320}, lay));
        assert(!compute_rga_source_layout(PixelFormat::NV16, 1920, 1080, 1920, RoiRect{800, 380, 320, 319}, lay));
        assert(!compute_rga_source_layout(PixelFormat::NV12, 1920, 1080, 1918, center320, lay));
        assert(!compute_rga_source_layout(PixelFormat::RGB3, 1920, 1080, 0, center320, lay));
        assert(!compute_rga_source_layout(PixelFormat::NV16, 1920, 1080, 1920, RoiRect{2147483646, 0, 320, 320}, lay));
        assert(!lay.supported);
        assert(!compute_rga_source_layout(PixelFormat::NV16, 1920, 1080, 1920, RoiRect{801, 380, 320, 320}, lay));
        // NV24 不走 RGA 零拷贝，返回 false 回落 CPU
        assert(!compute_rga_source_layout(PixelFormat::NV24, 1920, 1080, 1920, center320, lay));
    }

    std::cout << "[vision_core_test] all assertions passed\n";
    return 0;
}
