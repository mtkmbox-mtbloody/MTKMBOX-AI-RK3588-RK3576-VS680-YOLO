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

#include "aiyolo/vision/inference_pool.hpp"

#include <algorithm>
#include <utility>

namespace aiyolo::vision {

namespace {
constexpr NpuCoreMode worker_cores[] = {NpuCoreMode::Core0, NpuCoreMode::Core1, NpuCoreMode::Core2};
}

std::string requested_core_summary(int workers, NpuCoreMode single_core) {
    if (workers <= 1) return npu_core_mode_to_string(single_core);
    std::string summary;
    for (int i = 0; i < std::min(workers, 3); ++i) {
        if (i > 0) summary += ",";
        summary += npu_core_mode_to_string(worker_cores[i]);
    }
    return summary;
}

MultiCoreInferencePool::MultiCoreInferencePool(BackendFactory factory, ResultCallback on_result)
    : factory_(std::move(factory)), on_result_(std::move(on_result)) {}

MultiCoreInferencePool::~MultiCoreInferencePool() {
    stop();
}

bool MultiCoreInferencePool::start(
    const ModelSpec& base_spec,
    const InferencePoolConfig& cfg,
    std::string& err,
    bool run_trial_infer) {
    stop();
    cfg_ = cfg;
    const int requested = cfg.multi_core ? std::clamp(cfg.worker_threads, 1, 3) : 1;

    std::vector<std::unique_ptr<IInferenceBackend>> loaded;
    loaded.reserve(static_cast<std::size_t>(requested));

    for (int i = 0; i < requested; ++i) {
        auto backend = factory_(i);
        if (!backend) {
            err = "inference backend factory returned null for worker " + std::to_string(i);
            for (auto& prev : loaded) prev->unload();
            return false;
        }
        ModelSpec worker_spec = base_spec;
        if (cfg.multi_core && requested > 1) {
            worker_spec.npu_core_mode = worker_cores[i];
        }
        std::string load_err;
        if (!backend->load(worker_spec, load_err)) {
            err = "worker " + std::to_string(i) + " load failed: " + load_err;
            for (auto& prev : loaded) prev->unload();
            return false;
        }
        loaded.push_back(std::move(backend));
    }

    // R05: 首次加载/切换时对第 0 号 Worker 执行一次合成帧真实推理试跑，确保输入输出与解码链路贯通
    if (run_trial_infer && !loaded.empty()) {
        VideoFrame trial_vf;
        trial_vf.frame_id = 0;
        trial_vf.width = std::max(32, base_spec.input_width);
        trial_vf.height = std::max(32, base_spec.input_height);
        trial_vf.bytes_per_line = trial_vf.width * 3;
        trial_vf.format = PixelFormat::RGB3;
        trial_vf.data.assign(static_cast<std::size_t>(trial_vf.width) * static_cast<std::size_t>(trial_vf.height) * 3U, 114);
        InferenceParams trial_params;
        trial_params.use_rga = false;
        trial_params.roi.full_frame = true;
        DetectionFrame trial_out;
        std::string trial_err;
        if (!loaded[0]->infer(trial_vf, trial_params, trial_out, trial_err)) {
            err = "model trial inference failed: " + trial_err;
            for (auto& prev : loaded) prev->unload();
            return false;
        }
    }

    {
        std::lock_guard<std::mutex> qlk(queue_mu_);
        stopping_ = false;
        pending_.reset();
        inflight_workers_ = 0;
        current_dispatch_gen_ = 0;
        has_dispatch_gen_ = false;
        current_gen_seq_ = 0;
    }
    {
        std::lock_guard<std::mutex> dlk(deliver_mu_);
        last_emitted_gen_ = 0;
        has_emitted_gen_ = false;
        last_emitted_gen_seq_ = 0;
        last_emitted_frame_id_ = 0;
        reorder_buf_.clear();
    }
    {
        std::lock_guard<std::mutex> elk(err_mu_);
        last_error_.clear();
    }
    submitted_.store(0, std::memory_order_relaxed);
    overwritten_pending_.store(0, std::memory_order_relaxed);
    completed_.store(0, std::memory_order_relaxed);
    stale_dropped_.store(0, std::memory_order_relaxed);
    errors_.store(0, std::memory_order_relaxed);

    backends_ = std::move(loaded);
    active_workers_.store(requested, std::memory_order_relaxed);
    {
        bool all_applied = !backends_.empty();
        std::string summary;
        for (std::size_t i = 0; i < backends_.size(); ++i) {
            if (!backends_[i]->core_mask_applied()) {
                all_applied = false;
            }
            if (i > 0) summary += ",";
            summary += npu_core_mode_to_string(backends_[i]->actual_core_mask());
        }
        core_mask_applied_.store(all_applied, std::memory_order_relaxed);
        std::lock_guard<std::mutex> mlk(meta_mu_);
        actual_core_mask_summary_ = summary.empty() ? "auto" : summary;
    }
    workers_.reserve(static_cast<std::size_t>(requested));
    for (int i = 0; i < requested; ++i) {
        workers_.emplace_back(&MultiCoreInferencePool::worker_loop, this, i);
    }
    return true;
}

void MultiCoreInferencePool::stop() {
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stopping_ = true;
        pending_.reset();
    }
    queue_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();
    {
        std::lock_guard<std::mutex> dlk(deliver_mu_);
        reorder_buf_.clear();
    }
    for (auto& b : backends_) {
        if (b) {
            b->unload();
        }
    }
    backends_.clear();
    active_workers_.store(0, std::memory_order_relaxed);
    core_mask_applied_.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> mlk(meta_mu_);
        actual_core_mask_summary_ = "auto";
    }
}

void MultiCoreInferencePool::submit(VideoFrame frame, InferenceParams params, std::uint64_t epoch) {
    submitted_.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        if (stopping_) {
            return;
        }
        if (pending_.has_value()) {
            overwritten_pending_.fetch_add(1, std::memory_order_relaxed);
        }
        pending_ = PendingTask{
            std::move(frame),
            std::move(params),
            epoch,
            std::chrono::steady_clock::now(),
        };
    }
    queue_cv_.notify_one();
}

void MultiCoreInferencePool::wait_idle() {
    std::unique_lock<std::mutex> lk(queue_mu_);
    inflight_cv_.wait(lk, [this]() { return inflight_workers_ == 0 && !pending_.has_value(); });
}

void MultiCoreInferencePool::flush_inflight() {
    {
        std::unique_lock<std::mutex> lk(queue_mu_);
        pending_.reset();
        inflight_cv_.wait(lk, [this]() { return inflight_workers_ == 0 && !pending_.has_value(); });
    }
    std::lock_guard<std::mutex> dlk(deliver_mu_);
    reorder_buf_.clear();
}

void MultiCoreInferencePool::worker_loop(int worker_index) {
    IInferenceBackend* backend = backends_[static_cast<std::size_t>(worker_index)].get();
    while (true) {
        PendingTask task;
        std::uint64_t gen_seq = 0;
        {
            std::unique_lock<std::mutex> lk(queue_mu_);
            queue_cv_.wait(lk, [this]() { return stopping_ || pending_.has_value(); });
            if (stopping_ && !pending_.has_value()) {
                return;
            }
            task = std::move(*pending_);
            pending_.reset();
            ++inflight_workers_;

            // R10: 在分发入池时即按代次赋予严格从 1 开始的连续序号 gen_seq，保证首帧绝不因晚完成被丢弃
            if (!has_dispatch_gen_ || task.frame.signal_generation != current_dispatch_gen_) {
                has_dispatch_gen_ = true;
                current_dispatch_gen_ = task.frame.signal_generation;
                current_gen_seq_ = 0;
            }
            gen_seq = ++current_gen_seq_;
        }

        const double q_wait_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - task.submitted_at).count();
        const std::uint64_t gen = task.frame.signal_generation;

        DetectionFrame out;
        std::string err;
        const bool ok = backend->infer(task.frame, task.params, out, err);
        if (!ok) {
            errors_.fetch_add(1, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> elk(err_mu_);
                last_error_ = err;
            }
            deliver_result(gen, gen_seq, task.epoch, std::nullopt, std::move(task.frame));
        } else {
            out.timings_ms.queue_wait_ms = q_wait_ms;
            completed_.fetch_add(1, std::memory_order_relaxed);
            deliver_result(out.signal_generation, gen_seq, task.epoch, std::move(out), std::move(task.frame));
        }

        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            --inflight_workers_;
            if (inflight_workers_ == 0 && !pending_.has_value()) {
                inflight_cv_.notify_all();
            }
        }
    }
}

void MultiCoreInferencePool::deliver_result(
    std::uint64_t signal_generation,
    std::uint64_t gen_seq,
    std::uint64_t epoch,
    std::optional<DetectionFrame> out,
    VideoFrame frame) {
    std::lock_guard<std::mutex> lk(deliver_mu_);

    if (has_emitted_gen_ && signal_generation < last_emitted_gen_) {
        if (out.has_value()) {
            stale_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    if (!has_emitted_gen_ || signal_generation > last_emitted_gen_) {
        has_emitted_gen_ = true;
        last_emitted_gen_ = signal_generation;
        last_emitted_gen_seq_ = 0;  // R10: 始终从 0 起步，期待每代首帧 gen_seq == 1
        last_emitted_frame_id_ = 0;
        reorder_buf_.clear();
    }

    if (cfg_.ooo_policy == OutOfOrderPolicy::DropStale || active_workers_.load(std::memory_order_relaxed) <= 1) {
        if (!out.has_value()) {
            return;
        }
        if (out->frame_id <= last_emitted_frame_id_) {
            stale_dropped_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        last_emitted_frame_id_ = out->frame_id;
        last_emitted_gen_seq_ = std::max(last_emitted_gen_seq_, gen_seq);
        if (on_result_) {
            on_result_(std::move(*out), frame, epoch);
        }
        return;
    }

    // R10 ReorderStrict：以每代 1-based gen_seq 严格保序；失败任务用 std::nullopt 显式推进避免死等
    if (gen_seq <= last_emitted_gen_seq_) {
        if (out.has_value()) {
            stale_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        return;
    }
    reorder_buf_.emplace(gen_seq, OrderedItem{std::move(out), std::move(frame), epoch});

    while (!reorder_buf_.empty()) {
        auto it = reorder_buf_.begin();
        const bool is_next = (it->first == last_emitted_gen_seq_ + 1);
        const bool overflow = reorder_buf_.size() > std::max<std::size_t>(2, cfg_.max_reorder_buffer);
        if (!is_next && !overflow) {
            break;
        }
        last_emitted_gen_seq_ = it->first;
        if (it->second.det.has_value()) {
            if (it->second.det->frame_id > last_emitted_frame_id_) {
                last_emitted_frame_id_ = it->second.det->frame_id;
                if (on_result_) {
                    on_result_(std::move(*it->second.det), it->second.frame, it->second.epoch);
                }
            } else {
                stale_dropped_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        reorder_buf_.erase(it);
    }
}

InferencePoolStats MultiCoreInferencePool::stats() const {
    InferencePoolStats s;
    s.submitted = submitted_.load(std::memory_order_relaxed);
    s.overwritten_pending = overwritten_pending_.load(std::memory_order_relaxed);
    s.completed = completed_.load(std::memory_order_relaxed);
    s.stale_dropped = stale_dropped_.load(std::memory_order_relaxed);
    s.errors = errors_.load(std::memory_order_relaxed);
    return s;
}

std::string MultiCoreInferencePool::last_error() const {
    std::lock_guard<std::mutex> lk(err_mu_);
    return last_error_;
}

std::string MultiCoreInferencePool::actual_core_mask_summary() const {
    std::lock_guard<std::mutex> lk(meta_mu_);
    return actual_core_mask_summary_;
}

}  // namespace aiyolo::vision
