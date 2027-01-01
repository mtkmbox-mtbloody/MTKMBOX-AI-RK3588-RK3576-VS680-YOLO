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

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "aiyolo/vision/inference_backend.hpp"
#include "aiyolo/vision/types.hpp"

namespace aiyolo::vision {

enum class OutOfOrderPolicy {
    DropStale,      // 推荐：丢弃晚于最新已提交帧的过期旧帧，零阻塞、零跟踪倒退
    ReorderStrict,  // 严格按每代连续出队序号 gen_seq 升序重排后再输出（R10 修复首帧丢失）
};

struct InferencePoolConfig {
    bool multi_core = false;
    int worker_threads = 1;  // 范围 [1, 3]；single_core 时强制为 1
    OutOfOrderPolicy ooo_policy = OutOfOrderPolicy::DropStale;
    std::size_t max_reorder_buffer = 6;
};

// Mirrors the per-worker assignment, independent of the saved single-worker preference.
std::string requested_core_summary(int workers, NpuCoreMode single_core);

struct InferencePoolStats {
    std::uint64_t submitted = 0;
    std::uint64_t overwritten_pending = 0;
    std::uint64_t completed = 0;
    std::uint64_t stale_dropped = 0;
    std::uint64_t errors = 0;
};

// 零共享可写状态的单核/多核 NPU 推理池：
// - 每个 Worker 线程独占独立 IInferenceBackend（独立 rknn_context 与 RGA/输出缓冲）；
// - 入口单槽邮箱覆盖防积压，出口单线程序列化回调绑定同帧像素与检测框，保证 DynamicTracker 零竞态、零时间倒流；
// - 支持 flush_inflight() 排空全部在途 DMA-BUF 租约后再关闭采集设备（R11）。
class MultiCoreInferencePool {
public:
    using BackendFactory = std::function<std::unique_ptr<IInferenceBackend>(int worker_index)>;
    using ResultCallback = std::function<void(DetectionFrame&&, const VideoFrame&, std::uint64_t epoch)>;

    MultiCoreInferencePool(BackendFactory factory, ResultCallback on_result);
    ~MultiCoreInferencePool();

    MultiCoreInferencePool(const MultiCoreInferencePool&) = delete;
    MultiCoreInferencePool& operator=(const MultiCoreInferencePool&) = delete;

    // R05: 启动前可选择执行 1 次真实尺寸试跑验证，失败自动卸载不破坏调用方旧状态
    bool start(const ModelSpec& base_spec, const InferencePoolConfig& cfg, std::string& err, bool run_trial_infer = false);
    void stop();

    // 提交最新一帧；若所有核均忙且待推理槽位已有旧帧，则覆盖旧帧避免排队延迟累积。
    void submit(VideoFrame frame, InferenceParams params, std::uint64_t epoch = 0);

    // 等待待处理槽与全部在途 Worker 自然处理完毕（不取消 pending_）。
    void wait_idle();

    // R11: 清空待推理槽位并等待全部正在推理的 Worker 完成，确保所有 VideoFrame::buffer_lease 全部释放。
    void flush_inflight();

    InferencePoolStats stats() const;
    std::string last_error() const;
    int active_worker_count() const { return active_workers_.load(std::memory_order_relaxed); }
    std::string actual_core_mask_summary() const;
    bool core_mask_applied() const { return core_mask_applied_.load(std::memory_order_relaxed); }

private:
    struct PendingTask {
        VideoFrame frame;
        InferenceParams params;
        std::uint64_t epoch = 0;
        std::chrono::steady_clock::time_point submitted_at;
    };

    struct OrderedItem {
        std::optional<DetectionFrame> det;
        VideoFrame frame;
        std::uint64_t epoch = 0;
    };

    void worker_loop(int worker_index);
    void deliver_result(
        std::uint64_t signal_generation,
        std::uint64_t gen_seq,
        std::uint64_t epoch,
        std::optional<DetectionFrame> out,
        VideoFrame frame);

    BackendFactory factory_;
    ResultCallback on_result_;
    InferencePoolConfig cfg_;
    std::atomic<int> active_workers_{0};
    std::atomic<bool> core_mask_applied_{false};
    mutable std::mutex meta_mu_;
    std::string actual_core_mask_summary_ = "auto";

    std::vector<std::unique_ptr<IInferenceBackend>> backends_;
    std::vector<std::thread> workers_;

    mutable std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::condition_variable inflight_cv_;
    bool stopping_ = false;
    std::optional<PendingTask> pending_;
    int inflight_workers_ = 0;
    std::uint64_t current_dispatch_gen_ = 0;
    bool has_dispatch_gen_ = false;
    std::uint64_t current_gen_seq_ = 0;

    std::mutex deliver_mu_;
    std::uint64_t last_emitted_gen_ = 0;
    bool has_emitted_gen_ = false;
    std::uint64_t last_emitted_gen_seq_ = 0;
    std::uint64_t last_emitted_frame_id_ = 0;
    std::map<std::uint64_t, OrderedItem> reorder_buf_;

    mutable std::mutex err_mu_;
    std::string last_error_;

    std::atomic<std::uint64_t> submitted_{0};
    std::atomic<std::uint64_t> overwritten_pending_{0};
    std::atomic<std::uint64_t> completed_{0};
    std::atomic<std::uint64_t> stale_dropped_{0};
    std::atomic<std::uint64_t> errors_{0};
};

}  // namespace aiyolo::vision
