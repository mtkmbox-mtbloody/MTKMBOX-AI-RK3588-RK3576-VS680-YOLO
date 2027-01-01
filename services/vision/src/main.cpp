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

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

#ifdef AIYOLO_WITH_TURBOJPEG
#include <turbojpeg.h>
#endif

#include "aiyolo/vision/capture_backend.hpp"
#include "aiyolo/vision/coord_mapper.hpp"
#include "aiyolo/vision/edid_helper.hpp"
#include "aiyolo/vision/edid_state.hpp"
#include "aiyolo/vision/hdmi_loopout.hpp"
#include "aiyolo/vision/inference_backend.hpp"
#include "aiyolo/vision/inference_pool.hpp"
#include "aiyolo/vision/ipc_server.hpp"
#include "aiyolo/vision/json_lite.hpp"
#include "aiyolo/vision/model_loader.hpp"
#include "aiyolo/vision/preprocess.hpp"
#include "aiyolo/vision/roi_feedback.hpp"
#include "aiyolo/vision/tracker.hpp"

namespace {

std::atomic<bool> g_running{true};

void handle_signal(int) {
    g_running.store(false);
}

std::string json_esc(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c >= 0x20) oss << static_cast<char>(c);
                break;
        }
    }
    return oss.str();
}

std::string base64_encode(const std::uint8_t* data, std::size_t len) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (std::size_t i = 0; i < len; i += 3) {
        const std::uint32_t a = data[i];
        const std::uint32_t b = (i + 1 < len) ? data[i + 1] : 0U;
        const std::uint32_t c = (i + 2 < len) ? data[i + 2] : 0U;
        const std::uint32_t tri = (a << 16) | (b << 8) | c;
        out.push_back(kTab[(tri >> 18) & 0x3FU]);
        out.push_back(kTab[(tri >> 12) & 0x3FU]);
        out.push_back((i + 1 < len) ? kTab[(tri >> 6) & 0x3FU] : '=');
        out.push_back((i + 2 < len) ? kTab[tri & 0x3FU] : '=');
    }
    return out;
}

void draw_rect_rgb24(
    std::vector<std::uint8_t>& rgb,
    int w,
    int h,
    int x1,
    int y1,
    int x2,
    int y2,
    std::uint8_t cr,
    std::uint8_t cg,
    std::uint8_t cb,
    int thickness) {
    if (w <= 0 || h <= 0 || rgb.size() < static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U) {
        return;
    }
    x1 = std::clamp(x1, 0, w - 1);
    y1 = std::clamp(y1, 0, h - 1);
    x2 = std::clamp(x2, 0, w - 1);
    y2 = std::clamp(y2, 0, h - 1);
    if (x2 <= x1 || y2 <= y1) return;
    auto put = [&](int x, int y) {
        if (x < 0 || x >= w || y < 0 || y >= h) return;
        std::uint8_t* p = rgb.data() + (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)) * 3U;
        p[0] = cr;
        p[1] = cg;
        p[2] = cb;
    };
    for (int t = 0; t < thickness; ++t) {
        for (int x = x1; x <= x2; ++x) {
            put(x, y1 + t);
            put(x, y2 - t);
        }
        for (int y = y1; y <= y2; ++y) {
            put(x1 + t, y);
            put(x2 - t, y);
        }
    }
}

void fill_rect_rgb24(
    std::vector<std::uint8_t>& rgb,
    int w,
    int h,
    int x1,
    int y1,
    int x2,
    int y2,
    std::uint8_t cr,
    std::uint8_t cg,
    std::uint8_t cb) {
    if (w <= 0 || h <= 0 || rgb.size() < static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 3U) {
        return;
    }
    x1 = std::clamp(x1, 0, w - 1);
    y1 = std::clamp(y1, 0, h - 1);
    x2 = std::clamp(x2, 0, w - 1);
    y2 = std::clamp(y2, 0, h - 1);
    if (x2 < x1 || y2 < y1) return;
    for (int y = y1; y <= y2; ++y) {
        std::uint8_t* row = rgb.data() + (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x1)) * 3U;
        for (int x = x1; x <= x2; ++x) {
            row[0] = cr;
            row[1] = cg;
            row[2] = cb;
            row += 3;
        }
    }
}

// 轻量 5x7 ASCII 位图字库（零外部字体依赖、同帧像素级绑定、单标签耗时 <0.02ms）
const std::array<std::uint8_t, 7>& glyph_5x7(char ch) {
    static constexpr std::array<std::uint8_t, 7> kSpace = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    static constexpr std::array<std::uint8_t, 7> kHash  = {0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A};
    static constexpr std::array<std::uint8_t, 7> kPct   = {0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13};
    static constexpr std::array<std::uint8_t, 7> kDash  = {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
    static constexpr std::array<std::uint8_t, 7> kDot   = {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C};
    static constexpr std::array<std::uint8_t, 7> kColon = {0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00};
    static constexpr std::array<std::uint8_t, 7> kUnder = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F};
    static constexpr std::array<std::uint8_t, 7> kSlash = {0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10};
    static constexpr std::array<std::uint8_t, 7> kQuest = {0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04};
    static constexpr std::array<std::array<std::uint8_t, 7>, 10> kDigits = {{
        {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}, // 0
        {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}, // 1
        {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F}, // 2
        {0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E}, // 3
        {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}, // 4
        {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}, // 5
        {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}, // 6
        {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}, // 7
        {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}, // 8
        {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}, // 9
    }};
    static constexpr std::array<std::array<std::uint8_t, 7>, 26> kUpper = {{
        {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, // A
        {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E}, // B
        {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E}, // C
        {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C}, // D
        {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F}, // E
        {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}, // F
        {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F}, // G
        {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11}, // H
        {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E}, // I
        {0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C}, // J
        {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11}, // K
        {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}, // L
        {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11}, // M
        {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11}, // N
        {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}, // O
        {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10}, // P
        {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D}, // Q
        {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11}, // R
        {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}, // S
        {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04}, // T
        {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E}, // U
        {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04}, // V
        {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11}, // W
        {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11}, // X
        {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04}, // Y
        {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F}, // Z
    }};
    if (ch >= '0' && ch <= '9') return kDigits[static_cast<std::size_t>(ch - '0')];
    if (ch >= 'A' && ch <= 'Z') return kUpper[static_cast<std::size_t>(ch - 'A')];
    if (ch >= 'a' && ch <= 'z') return kUpper[static_cast<std::size_t>(ch - 'a')];
    switch (ch) {
        case ' ': return kSpace;
        case '#': return kHash;
        case '%': return kPct;
        case '-': return kDash;
        case '.': return kDot;
        case ':': return kColon;
        case '_': return kUnder;
        case '/': return kSlash;
        default: return kQuest;
    }
}

void draw_label_rgb24(
    std::vector<std::uint8_t>& rgb,
    int w,
    int h,
    int x,
    int y,
    const std::string& text,
    std::uint8_t bg_r,
    std::uint8_t bg_g,
    std::uint8_t bg_b,
    int scale) {
    if (text.empty() || w <= 0 || h <= 0) return;
    scale = std::clamp(scale, 1, 3);
    const int char_w = 6 * scale;
    const int char_h = 7 * scale;
    const int pad_x = 3 * scale;
    const int pad_y = 2 * scale;
    const int box_w = static_cast<int>(text.size()) * char_w + pad_x * 2 - scale;
    const int box_h = char_h + pad_y * 2;
    int lx = std::clamp(x, 0, std::max(0, w - box_w));
    int ly = y - box_h - 1;
    if (ly < 0) {
        ly = std::min(std::max(0, h - box_h), y + 2);
    }
    fill_rect_rgb24(rgb, w, h, lx, ly, lx + box_w - 1, ly + box_h - 1, bg_r, bg_g, bg_b);
    int cx = lx + pad_x;
    const int cy = ly + pad_y;
    for (char ch : text) {
        const auto& rows = glyph_5x7(ch);
        for (int r = 0; r < 7; ++r) {
            const std::uint8_t bits = rows[static_cast<std::size_t>(r)];
            for (int c = 0; c < 5; ++c) {
                if ((bits & (1U << (4 - c))) == 0) continue;
                fill_rect_rgb24(
                    rgb,
                    w,
                    h,
                    cx + c * scale,
                    cy + r * scale,
                    cx + (c + 1) * scale - 1,
                    cy + (r + 1) * scale - 1,
                    12,
                    14,
                    18);
            }
        }
        cx += char_w;
    }
}

void draw_boxes_on_rgb24(
    std::vector<std::uint8_t>& rgb,
    int w,
    int h,
    int src_w,
    int src_h,
    const aiyolo::vision::RoiRect& roi_px,
    bool is_cropped,
    const std::vector<aiyolo::vision::DetectionBox>& boxes) {
    if (boxes.empty() || w <= 0 || h <= 0) return;
    const double origin_x = is_cropped ? static_cast<double>(roi_px.x) : 0.0;
    const double origin_y = is_cropped ? static_cast<double>(roi_px.y) : 0.0;
    const double span_w = is_cropped && roi_px.width > 0 ? static_cast<double>(roi_px.width) : static_cast<double>(std::max(1, src_w));
    const double span_h = is_cropped && roi_px.height > 0 ? static_cast<double>(roi_px.height) : static_cast<double>(std::max(1, src_h));
    const double sx = static_cast<double>(w) / span_w;
    const double sy = static_cast<double>(h) / span_h;
    const int text_scale = (w >= 520) ? 2 : 1;
    for (const auto& b : boxes) {
        const int bx1 = static_cast<int>(std::llround((static_cast<double>(b.x1) - origin_x) * sx));
        const int by1 = static_cast<int>(std::llround((static_cast<double>(b.y1) - origin_y) * sy));
        const int bx2 = static_cast<int>(std::llround((static_cast<double>(b.x2) - origin_x) * sx));
        const int by2 = static_cast<int>(std::llround((static_cast<double>(b.y2) - origin_y) * sy));
        std::uint8_t cr = 34, cg = 197, cb = 94;
        int thick = 2;
        if (b.is_locked_target) {
            cr = 255; cg = 90; cb = 31; thick = 3;
        } else if (b.is_predicted) {
            cr = 245; cg = 158; cb = 11; thick = 2;
        }
        draw_rect_rgb24(rgb, w, h, bx1, by1, bx2, by2, cr, cg, cb, thick);

        std::string ascii_name;
        for (unsigned char ch : b.class_name) {
            if (ch >= 32 && ch <= 126) ascii_name.push_back(static_cast<char>(ch));
        }
        if (ascii_name.empty()) {
            ascii_name = "C" + std::to_string(b.class_id);
        }
        if (ascii_name.size() > 14) {
            ascii_name.resize(14);
        }
        std::string label = std::to_string(b.class_id) + ":" + ascii_name + " " +
                            std::to_string(static_cast<int>(std::llround(b.score * 100.0F))) + "%";
        draw_label_rgb24(rgb, w, h, bx1, by1, label, cr, cg, cb, text_scale);
    }
}

#ifdef AIYOLO_WITH_TURBOJPEG
class TurboJpegCache {
public:
    TurboJpegCache() : handle_(tjInitCompress()) {}
    ~TurboJpegCache() {
        if (handle_) {
            tjDestroy(handle_);
            handle_ = nullptr;
        }
    }
    bool encode_b64(
        std::uint64_t frame_id,
        const std::uint8_t* rgb24,
        int w,
        int h,
        int quality,
        std::string& out_b64) {
        if (!handle_ || !rgb24 || w <= 0 || h <= 0) return false;
        if (frame_id != 0 && frame_id == last_frame_id_ && quality == last_quality_ && !last_b64_.empty()) {
            out_b64 = last_b64_;
            return true;
        }
        unsigned char* jpeg_buf = nullptr;
        unsigned long jpeg_size = 0;
        const int rc = tjCompress2(
            handle_,
            rgb24,
            w,
            0,
            h,
            TJPF_RGB,
            &jpeg_buf,
            &jpeg_size,
            TJSAMP_420,
            std::clamp(quality, 30, 95),
            TJFLAG_FASTDCT);
        if (rc != 0 || !jpeg_buf || jpeg_size == 0) {
            if (jpeg_buf) tjFree(jpeg_buf);
            return false;
        }
        last_b64_ = base64_encode(jpeg_buf, static_cast<std::size_t>(jpeg_size));
        tjFree(jpeg_buf);
        last_frame_id_ = frame_id;
        last_quality_ = quality;
        out_b64 = last_b64_;
        return true;
    }

private:
    tjhandle handle_ = nullptr;
    std::uint64_t last_frame_id_ = 0;
    int last_quality_ = 0;
    std::string last_b64_;
};
#endif

const char* pixel_format_str(aiyolo::vision::PixelFormat f) {
    using aiyolo::vision::PixelFormat;
    switch (f) {
        case PixelFormat::NV12: return "NV12";
        case PixelFormat::NV16: return "NV16";
        case PixelFormat::NV24: return "NV24";
        case PixelFormat::BGR3: return "BGR3";
        case PixelFormat::RGB3: return "RGB3";
        case PixelFormat::YUYV: return "YUYV";
        default: return "Unknown";
    }
}

const char* lock_state_str(aiyolo::vision::TargetLockState s) {
    using aiyolo::vision::TargetLockState;
    switch (s) {
        case TargetLockState::Unlocked: return "UNLOCKED";
        case TargetLockState::Locked: return "LOCKED";
        case TargetLockState::Coasting: return "COASTING";
        case TargetLockState::Reacquire: return "REACQUIRE";
        case TargetLockState::Lost: return "LOST";
    }
    return "UNLOCKED";
}

const char* preprocess_path_str(aiyolo::vision::PreprocessPath p) {
    using aiyolo::vision::PreprocessPath;
    switch (p) {
        case PreprocessPath::RgaDmabuf: return "rga_dmabuf";
        case PreprocessPath::RgaCopy: return "rga_copy";
        case PreprocessPath::CpuRef: return "cpu_ref";
        case PreprocessPath::Simulated: return "simulated";
    }
    return "cpu_ref";
}

// R12: 统一规范化 NPU 核心掩码，兼容 core0 / core0_1 / core0_1_2 / core012 / CORE_0_1_2 / auto
std::string normalize_core_mask(const std::string& raw) {
    std::string s = raw;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (s == "core0" || s == "core_0") return "core0";
    if (s == "core1" || s == "core_1") return "core1";
    if (s == "core2" || s == "core_2") return "core2";
    if (s == "core0_1" || s == "core_0_1" || s == "core01") return "core0_1";
    if (s == "core0_1_2" || s == "core_0_1_2" || s == "core012") return "core0_1_2";
    return "auto";
}

aiyolo::vision::NpuCoreMode parse_core_mask(const std::string& raw) {
    using aiyolo::vision::NpuCoreMode;
    const std::string s = normalize_core_mask(raw);
    if (s == "core0") return NpuCoreMode::Core0;
    if (s == "core1") return NpuCoreMode::Core1;
    if (s == "core2") return NpuCoreMode::Core2;
    if (s == "core0_1") return NpuCoreMode::Core01;
    if (s == "core0_1_2") return NpuCoreMode::Core012;
    return NpuCoreMode::Auto;
}

struct LoadedRuntimeConfig {
    std::string driver_match = "hdmirx";
    std::uint32_t buffer_count = 4;
    bool use_rga = true;
    bool use_dmabuf = true;
    bool hdmi_loopout = false;
    std::string inference_mode = "single_core";
    int worker_threads = 1;
    std::string npu_core_mask = "core0";
    std::string out_of_order_policy = "drop_stale";
    bool native_int8_postprocess = true;
    int target_fps_limit = 0;

    bool detection_enabled = true;
    std::string active_model_id;
    std::string active_model_sha256;
    std::string active_model_manifest_sha256;
    float display_conf_threshold = 0.25F;
    aiyolo::vision::InferenceParams infer_params;

    bool preview_enabled = true;
    int preview_width = 640;
    int preview_height = 640;
    int preview_max_fps = 120;
    bool preview_idle_stop = true;

    bool tracker_enabled = true;
    aiyolo::vision::TrackerConfig tracker_cfg;

    bool require_first_boot_edid = true;
};

bool load_runtime_config(const std::string& path, LoadedRuntimeConfig& out, std::string& err) {
    aiyolo::vision::JsonValue root;
    if (!aiyolo::vision::parse_json_file(path, root, err)) {
        return false;
    }
    if (const auto* vis = root.get("vision"); vis && vis->is_object()) {
        out.driver_match = vis->get_string("driver_match", out.driver_match);
        out.buffer_count = static_cast<std::uint32_t>(std::clamp(vis->get_int("buffer_count", 4), 2, 8));
        out.use_rga = vis->get_bool("use_rga", true);
        out.use_dmabuf = vis->get_bool("use_dmabuf", true);
        out.hdmi_loopout = vis->get_bool("hdmi_loopout", false);
        out.inference_mode = vis->get_string("inference_mode", "single_core");
        out.worker_threads = std::clamp(vis->get_int("worker_threads", 1), 1, 3);
        out.npu_core_mask = normalize_core_mask(vis->get_string("npu_core_mask", "core0"));
        out.out_of_order_policy = vis->get_string("out_of_order_policy", "drop_stale");
        out.native_int8_postprocess = vis->get_bool("native_int8_postprocess", true);
        out.target_fps_limit = std::clamp(vis->get_int("target_fps_limit", 0), 0, 240);
    }
    if (const auto* det = root.get("detection"); det && det->is_object()) {
        out.detection_enabled = det->get_bool("enabled", true);
        out.active_model_id = det->get_string("active_model_id", "");
        out.active_model_sha256 = aiyolo::vision::to_lower_ascii_str(det->get_string("active_model_sha256", ""));
        out.active_model_manifest_sha256 = aiyolo::vision::to_lower_ascii_str(det->get_string("active_model_manifest_sha256", ""));
        out.display_conf_threshold = static_cast<float>(det->get_double("confidence_threshold", 0.25));
        out.infer_params.conf_threshold = out.display_conf_threshold;
        out.infer_params.nms_iou_threshold = static_cast<float>(det->get_double("nms_iou_threshold", 0.45));
        out.infer_params.max_detections = std::clamp(det->get_int("max_detections", 100), 1, 300);
        out.infer_params.use_rga = out.use_rga;
        if (const auto* roi = det->get("roi"); roi && roi->is_object()) {
            const std::string mode = roi->get_string("mode", "full");
            out.infer_params.roi.full_frame = (mode == "full");
            out.infer_params.roi.center_px = (mode == "center_px");
            out.infer_params.roi.pixel_width = std::clamp(roi->get_int("pixel_width", 320), 32, 3840);
            out.infer_params.roi.pixel_height = std::clamp(roi->get_int("pixel_height", 320), 32, 2160);
            out.infer_params.roi.x = roi->get_double("x", 0.0);
            out.infer_params.roi.y = roi->get_double("y", 0.0);
            out.infer_params.roi.width = roi->get_double("width", 1.0);
            out.infer_params.roi.height = roi->get_double("height", 1.0);
        }
        out.infer_params.enabled_class_ids.clear();
        if (const auto* cids = det->get("enabled_class_ids"); cids && cids->is_array()) {
            for (const auto& item : cids->arr_val) {
                if (item.is_number()) {
                    out.infer_params.enabled_class_ids.push_back(static_cast<int>(item.num_val));
                }
            }
        }
    }
    if (const auto* prev = root.get("preview"); prev && prev->is_object()) {
        out.preview_enabled = prev->get_bool("enabled", true);
        out.preview_width = std::clamp(prev->get_int("width", 640), 192, 960);
        out.preview_height = std::clamp(prev->get_int("height", 640), 192, 960);
        out.preview_max_fps = std::clamp(prev->get_int("max_fps", 120), 1, 120);
        out.preview_idle_stop = prev->get_bool("idle_stop_when_no_viewer", true);
    }
    if (const auto* trk = root.get("tracker"); trk && trk->is_object()) {
        out.tracker_enabled = trk->get_bool("enabled", true);
        out.tracker_cfg.high_thresh = static_cast<float>(trk->get_double("high_conf_threshold", 0.45));
        out.tracker_cfg.low_thresh = static_cast<float>(trk->get_double("low_conf_threshold", 0.15));
        out.tracker_cfg.weight_appearance = static_cast<float>(trk->get_double("appearance_weight", 0.20));
        out.tracker_cfg.gmc_enabled = trk->get_bool("gmc_enabled", true);
        out.tracker_cfg.max_coast_frames = std::clamp(trk->get_int("max_coast_frames", 12), 1, 60);
        out.tracker_cfg.coast_velocity_decay = static_cast<float>(trk->get_double("coast_velocity_decay", 0.95));
        out.tracker_cfg.reacquire_iou_min = static_cast<float>(trk->get_double("reacquire_iou_min", 0.15));
    }
    if (const auto* sys = root.get("system"); sys && sys->is_object()) {
        out.require_first_boot_edid = sys->get_bool("require_first_boot_edid", true);
    }
    return true;
}

bool is_valid_connector_token(const std::string& s) {
    if (s.empty() || s.size() > 64) return false;
    for (unsigned char c : s) {
        if (!std::isalnum(c) && c != '-' && c != '_' && c != '.') {
            return false;
        }
    }
    return true;
}

bool is_valid_candidate_id_token(const std::string& s) {
    if (s.empty() || s.size() > 64) return false;
    for (unsigned char c : s) {
        if (!std::isalnum(c) && c != '-' && c != '_') {
            return false;
        }
    }
    return true;
}

std::string make_vision_instance_id() {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    std::random_device rd;
    std::mt19937_64 gen(rd());
    const std::uint64_t r = gen();
    std::ostringstream oss;
    oss << "vis-" << ms << "-" << std::hex << std::setfill('0') << std::setw(8) << (r & 0xFFFFFFFFULL);
    return oss.str();
}

struct VisionHardwareProbe {
    bool rknpu_present = false;
    bool rknpu_accessible = false;
    std::string rknpu_node;
    bool rga_present = false;
    bool rga_accessible = false;
    bool python3_present = false;
    bool v4l2_ctl_present = false;
    std::vector<std::string> hdmirx_nodes;
};

bool binary_in_path_or_std(const char* name, const char* fallback_abs) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fallback_abs != nullptr && fs::is_regular_file(fallback_abs, ec)) {
#ifdef __linux__
        if (::access(fallback_abs, X_OK) == 0) return true;
#else
        return true;
#endif
    }
    const char* path_env = std::getenv("PATH");
    if (path_env == nullptr) return false;
    std::string ps(path_env);
#ifdef _WIN32
    const char sep = ';';
#else
    const char sep = ':';
#endif
    std::size_t start = 0;
    while (start <= ps.size()) {
        const std::size_t pos = ps.find(sep, start);
        const std::string dir = (pos == std::string::npos) ? ps.substr(start) : ps.substr(start, pos - start);
        if (!dir.empty()) {
            const fs::path cand = fs::path(dir) / name;
            if (fs::is_regular_file(cand, ec)) {
#ifdef __linux__
                if (::access(cand.c_str(), X_OK) == 0) return true;
#else
                return true;
#endif
            }
        }
        if (pos == std::string::npos) break;
        start = pos + 1;
    }
    return false;
}

VisionHardwareProbe probe_vision_hardware(const std::string& driver_match) {
    namespace fs = std::filesystem;
    VisionHardwareProbe p;
    auto check_dev = [](const char* path, bool& present, bool& accessible) {
        std::error_code ec;
        if (fs::exists(path, ec)) {
            present = true;
#ifdef __linux__
            accessible = (::access(path, R_OK | W_OK) == 0);
#else
            accessible = false;
#endif
        }
    };
    check_dev("/dev/rknpu", p.rknpu_present, p.rknpu_accessible);
    if (p.rknpu_present) {
        p.rknpu_node = "/dev/rknpu";
    } else {
        // R16: 不再盲猜 /dev/dri/renderD129，仅在 sysfs 明确指向 rknpu 驱动时确认 DRM 渲染节点归属 NPU
        std::error_code ec;
        const fs::path drm_sys("/sys/class/drm");
        if (fs::is_directory(drm_sys, ec)) {
            for (const auto& ent : fs::directory_iterator(drm_sys, ec)) {
                const std::string name = ent.path().filename().string();
                if (name.rfind("renderD", 0) != 0) continue;
                bool is_rknpu = false;
                std::ifstream uev(ent.path() / "device" / "uevent");
                std::string line;
                while (std::getline(uev, line)) {
                    if (aiyolo::vision::to_lower_ascii_str(line).find("rknpu") != std::string::npos) {
                        is_rknpu = true;
                        break;
                    }
                }
                if (!is_rknpu) {
                    const fs::path drv = ent.path() / "device" / "driver";
                    if (fs::exists(drv, ec)) {
                        const auto canon = fs::canonical(drv, ec);
                        if (!ec && aiyolo::vision::to_lower_ascii_str(canon.filename().string()).find("rknpu") != std::string::npos) {
                            is_rknpu = true;
                        }
                    }
                }
                if (is_rknpu) {
                    const std::string dev_path = "/dev/dri/" + name;
                    check_dev(dev_path.c_str(), p.rknpu_present, p.rknpu_accessible);
                    if (p.rknpu_present) {
                        p.rknpu_node = dev_path;
                        break;
                    }
                }
            }
        }
    }
    check_dev("/dev/rga", p.rga_present, p.rga_accessible);
    p.python3_present = binary_in_path_or_std("python3", "/usr/bin/python3");
    p.v4l2_ctl_present = binary_in_path_or_std("v4l2-ctl", "/usr/bin/v4l2-ctl");
    for (const auto& n : aiyolo::vision::discover_hdmirx_nodes("/sys/class/video4linux", driver_match)) {
        p.hdmirx_nodes.push_back(n.path);
    }
    return p;
}

class FpsEstimator {
public:
    void tick() {
        const auto now = std::chrono::steady_clock::now();
        last_tick_ = now;
        has_tick_ = true;
        ++count_;
        const double sec = std::chrono::duration<double>(now - win_start_).count();
        if (sec >= 1.0) {
            fps_ = static_cast<double>(count_) / sec;
            count_ = 0;
            win_start_ = now;
        }
    }
    double fps() const {
        if (!has_tick_) return 0.0;
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - last_tick_).count() > 2.0) {
            return 0.0;
        }
        return fps_;
    }
    void reset() {
        count_ = 0;
        fps_ = 0.0;
        has_tick_ = false;
        win_start_ = std::chrono::steady_clock::now();
    }

private:
    std::chrono::steady_clock::time_point win_start_ = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_tick_ = std::chrono::steady_clock::now();
    std::uint64_t count_ = 0;
    double fps_ = 0.0;
    bool has_tick_ = false;
};

struct BoundPreviewFrame {
    bool valid = false;
    std::uint64_t frame_id = 0;
    std::uint64_t signal_generation = 0;
    int width = 0;
    int height = 0;
    int source_width = 0;
    int source_height = 0;
    aiyolo::vision::RoiRect roi_px;
    std::vector<aiyolo::vision::DetectionBox> boxes;
    std::vector<std::uint8_t> rgb24;
};

// T11 / E03 / E06 / R4 附加检查: 委托给独立进程组 + 统一总截止时间 + 强杀滞留检测
aiyolo::vision::SubprocessPgroupResult run_edid_helper_ex(
    const std::string& script_path,
    const std::vector<std::string>& extra_args,
    int timeout_sec = 25) {
    std::vector<std::string> args;
    args.reserve(extra_args.size() + 1);
    const bool native = script_path == "/opt/aiyolo/bin/aiyolo-helper";
    args.push_back(native ? "edid_cloner" : script_path);
    for (const auto& a : extra_args) {
        args.push_back(a);
    }
    return aiyolo::vision::run_subprocess_with_pgroup_deadline_ex(
        native ? script_path : "python3", args, std::max(3, timeout_sec) * 1000);
}

struct EdidJobRecord {
    std::uint64_t req_id = 0;
    std::string op;
    std::string connector;
    std::string candidate_id;
    std::string expected_sha256;
    std::string mode;
    int expected_bytes = 0;
    std::string state;  // queued | running | completed | failed
    int exit_code = -1;
    std::string reply_json;
    std::int64_t created_ms = 0;
    std::int64_t finished_ms = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::string mode = "probe";
    std::string driver_match = "hdmirx";
    std::string config_path = "/var/lib/aiyolo/config.json";
    std::string models_dir = "/var/lib/aiyolo/models";
    std::string socket_path = "/run/aiyolo-vision/vision.sock";
    std::string edid_dir = "/var/lib/aiyolo/edid";
    std::string edid_script = "/opt/aiyolo/scripts/board/edid_cloner.py";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--driver-match" && i + 1 < argc) {
            driver_match = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--models-dir" && i + 1 < argc) {
            models_dir = argv[++i];
        } else if (arg == "--socket" && i + 1 < argc) {
            socket_path = argv[++i];
        } else if (arg == "--edid-dir" && i + 1 < argc) {
            edid_dir = argv[++i];
        } else if (arg == "--edid-script" && i + 1 < argc) {
            edid_script = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: aiyolo-vision [--mode probe|run] [--driver-match hdmirx] "
                         "[--config /var/lib/aiyolo/config.json] [--models-dir /var/lib/aiyolo/models] "
                         "[--socket /run/aiyolo-vision/vision.sock] [--edid-dir /var/lib/aiyolo/edid] "
                         "[--edid-script /opt/aiyolo/scripts/board/edid_cloner.py]\n";
            return 0;
        }
    }

    auto probe_infer = aiyolo::vision::create_rknn_inference_backend();
    std::cout << "[aiyolo-vision] backend=" << probe_infer->backend_name() << "\n";

    const auto nodes = aiyolo::vision::discover_hdmirx_nodes("/sys/class/video4linux", driver_match);
    std::cout << "[aiyolo-vision] discovered_hdmirx_nodes=" << nodes.size() << "\n";
    for (const auto& n : nodes) {
        std::cout << "  - " << n.path << " name=\"" << n.name << "\" driver=\"" << n.driver << "\"\n";
    }
    if (mode == "probe") {
        return 0;
    }

    std::mutex state_mu;
    std::mutex pipeline_mu;  // 串行化模型切换与重载，保证 4GB 内存不会并发加载两份模型
    LoadedRuntimeConfig rcfg;
    rcfg.driver_match = driver_match;
    std::string cfg_err;
    if (!load_runtime_config(config_path, rcfg, cfg_err)) {
        std::cerr << "[aiyolo-vision] config fallback (" << cfg_err << "), using defaults\n";
    }

    std::atomic<bool> reload_requested{true};
    std::atomic<bool> reload_loopout_requested{false};
    std::atomic<bool> capture_reopen_requested{false};
    std::atomic<bool> detection_enabled{rcfg.detection_enabled};
    aiyolo::vision::HdmiLoopout loopout;
    loopout.configure(rcfg.hdmi_loopout);
    std::atomic<std::uint64_t> active_epoch{1};
    std::atomic<std::int64_t> last_preview_viewer_ms{0};

    aiyolo::vision::DynamicTracker tracker(rcfg.tracker_cfg);
    aiyolo::vision::GmcLumaGrid prev_gmc_grid;
    bool has_prev_gmc_grid = false;

    aiyolo::vision::DetectionFrame latest_frame;
    BoundPreviewFrame latest_preview;
    // A live crop and a single IPC reader pin. Never hold a V4L2 lease for logging.
    struct DecisionCrop {
        std::uint64_t id, generation, captured_ns;
        int w = 0, h = 0;
        std::vector<std::uint8_t> rgb;
    };
    std::shared_ptr<DecisionCrop> decision_crop, pinned_crop;
    std::int64_t debug_until_ms = 0;
    aiyolo::vision::RuntimeCounters counters;
    FpsEstimator cap_fps;
    FpsEstimator infer_fps;
    FpsEstimator preview_fps;
    auto last_preview_encode_tp = std::chrono::steady_clock::now() - std::chrono::seconds(1);

    bool signal_locked = false;
    std::string input_timing = "未锁定信号";
    std::string pixel_format = "未知";
    std::string active_preprocess_path = "cpu_ref";
    std::string last_error;
    aiyolo::vision::RoiFeedback roi_feedback;
    std::uint64_t last_track_ts_ns = 0;

    const std::string vision_instance_id = make_vision_instance_id();

    // F01/E03/E05/T05/T11: 单一统一结构保存磁盘绑定、本次核验、暂停重绑、采集许可与子进程残存保护状态
    aiyolo::vision::EdidRuntimeState edid_state;
    edid_state.capture_allowed = !rcfg.require_first_boot_edid;
    edid_state.gate_state = rcfg.require_first_boot_edid ? "waiting_hdmi_out_monitor" : "disabled";

    // E06: 单一设备执行器异步请求队列（带单调 req_id，IPC 线程零阻塞，STATUS/PREVIEW 随时可用）
    std::mutex edid_req_mu;
    std::uint64_t next_edid_req_id = 1;
    std::optional<EdidJobRecord> active_edid_job;
    std::map<std::uint64_t, EdidJobRecord> edid_jobs;

    auto has_pending_edid_job = [&]() -> bool {
        std::lock_guard<std::mutex> elk(edid_req_mu);
        return active_edid_job.has_value() && active_edid_job->state == "queued";
    };

    // R05/R11/R12/F04/F06: pipeline_mu 独占 last_good_spec/loaded_model_sig；跨线程读取通过 atomic + state_mu 快照完成
    std::atomic<bool> pool_ready{false};
    std::atomic<bool> switch_in_progress{false};
    std::string last_switch_op_id;
    std::string last_switch_outcome = "idle";
    std::string loaded_model_sig;
    std::optional<aiyolo::vision::ModelSpec> last_good_spec;
    aiyolo::vision::InferencePoolConfig last_good_pool_cfg;
    std::string applied_capture_sig;

    std::string loaded_model_id;
    std::string loaded_model_sha256;
    std::string loaded_model_manifest_sha256;
    // Only in memory. A lost browser or LAN connection restores configured classes.
    int car_class = -1;
    std::string car_owner;
    std::int64_t car_until = 0;
    bool car_filter = false;
    int loaded_model_input_w = 0;
    int loaded_model_input_h = 0;
    std::uint32_t desired_buffer_count = rcfg.buffer_count;
    std::uint32_t actual_buffer_count = 0;

    auto now_steady_ms = []() -> std::int64_t {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };

    auto display_buffer_budget = [&loopout](const LoadedRuntimeConfig& c) -> std::uint32_t {
        if (!c.hdmi_loopout || !loopout.supported()) return 0;
        return aiyolo::vision::loopout_buffer_count(c.worker_threads,
            c.inference_mode == "multi_core" && c.out_of_order_policy == "reorder_strict");
    };
    auto make_capture_sig = [&display_buffer_budget](const LoadedRuntimeConfig& c) -> std::string {
        const std::uint32_t eff_bufs = std::max(
            c.buffer_count, static_cast<std::uint32_t>(std::max(2, c.worker_threads + 2)));
        return c.driver_match + "|" + std::to_string(eff_bufs) + "|" +
               std::to_string(c.worker_threads) + "|" +
               (c.use_rga ? "1" : "0") + "|" + (c.use_dmabuf ? "1" : "0") + "|" +
               std::to_string(display_buffer_budget(c));
    };

    auto make_invalidated_frame_locked = [&]() -> aiyolo::vision::DetectionFrame {
        aiyolo::vision::DetectionFrame inv;
        inv.frame_id = 0;
        inv.signal_generation = counters.signal_generation;
        inv.vision_instance_id = vision_instance_id;
        inv.source_width = 0;
        inv.source_height = 0;
        inv.roi_px = aiyolo::vision::RoiRect{0, 0, 0, 0};
        inv.letterbox = aiyolo::vision::LetterboxTransform{0, 0, 0.0, 0.0, 0.0};
        return inv;
    };

    auto clear_stale_outputs_locked = [&]() {
        // G05: 整帧失效清理（清空 frame_id、roi_px、letterbox 与模型摘要，杜绝暂停/换模/断线后残留旧 320x320 直裁指标）
        latest_frame = make_invalidated_frame_locked();
        decision_crop.reset();
        pinned_crop.reset();
        debug_until_ms = 0;
        latest_preview.valid = false;
        latest_preview.boxes.clear();
        latest_preview.rgb24.clear();
        tracker.reset();
        has_prev_gmc_grid = false;
        roi_feedback.reset();
        last_track_ts_ns = 0;
        infer_fps.reset();
        preview_fps.reset();
    };

    aiyolo::vision::MultiCoreInferencePool pool(
        [](int) { return aiyolo::vision::create_rknn_inference_backend(); },
        [&](aiyolo::vision::DetectionFrame&& df, const aiyolo::vision::VideoFrame& src_vf, std::uint64_t epoch) {
            // R11: 丢弃暂停、断线、切分辨率或切模型前的在途旧结果，绝不回写陈旧检测框
            if (epoch != active_epoch.load() || !detection_enabled.load()) {
                return;
            }

            // R13 & R03: 若需要外观特征、GMC 或当前存在活跃预览观看者，按需获取 CPU 像素副本（零拷贝租约仍存活）
            bool need_app = false;
            bool need_gmc = false;
            bool need_preview = false;
            bool prepare_crop = false;
            int prev_w = 640;
            int prev_h = 360;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                prepare_crop = rcfg.preview_enabled && !df.boxes.empty() && !df.simulated &&
                               debug_until_ms > now_steady_ms();
                need_app = rcfg.tracker_enabled && rcfg.tracker_cfg.weight_appearance > 0.001F && !df.boxes.empty();
                need_gmc = rcfg.tracker_enabled && rcfg.tracker_cfg.gmc_enabled;
                const bool viewer_active =
                    !rcfg.preview_idle_stop || ((now_steady_ms() - last_preview_viewer_ms.load()) <= 3000);
                if (rcfg.preview_enabled && viewer_active) {
                    const auto now = std::chrono::steady_clock::now();
                    const auto min_gap = std::chrono::microseconds(1000000 / std::max(1, rcfg.preview_max_fps));
                    if (now - last_preview_encode_tp >= min_gap) {
                        need_preview = true;
                        last_preview_encode_tp = now;
                        prev_w = rcfg.preview_width;
                        prev_h = rcfg.preview_height;
                    }
                }
            }

            const aiyolo::vision::VideoFrame* pixel_vf = &src_vf;
            aiyolo::vision::VideoFrame mat_vf;
            if ((need_app || need_gmc || need_preview || !df.boxes.empty()) && src_vf.cpu_pixels().empty() && src_vf.materialize_cpu) {
                mat_vf = src_vf;
                if (src_vf.materialize_cpu(mat_vf.data) && !mat_vf.data.empty()) {
                    pixel_vf = &mat_vf;
                }
            }

            // Stage only the current crop. Encode only when the rule actually logs a decision.
            std::shared_ptr<DecisionCrop> crop;
            if (prepare_crop && df.roi_px.width > 0 && df.roi_px.height > 0) {
                crop = std::make_shared<DecisionCrop>();
                crop->id = df.frame_id;
                crop->generation = df.signal_generation;
                crop->captured_ns = df.monotonic_ts_ns;
                if (!aiyolo::vision::render_preview_roi_rgb24(*pixel_vf, df.roi_px, 640, 640,
                                                             crop->w, crop->h, crop->rgb)) {
                    crop.reset();
                }
            }
            bool do_preview_render = false;
            std::uint64_t preview_fid = 0;
            std::uint64_t preview_gen = 0;
            int preview_src_w = 0;
            int preview_src_h = 0;
            aiyolo::vision::RoiRect preview_crop_roi{};
            std::vector<aiyolo::vision::DetectionBox> preview_boxes;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                if (epoch != active_epoch.load() || !signal_locked || !detection_enabled.load() ||
                    !pool_ready.load(std::memory_order_acquire)) {
                    return;
                }

                infer_fps.tick();
                counters.inferred_frames++;
                active_preprocess_path = preprocess_path_str(df.preprocess_path);
                df.roi_changed_ns = roi_feedback.update(*pixel_vf, df.roi_px);

                if (rcfg.tracker_enabled) {
                    float dt_sec = 0.033F;
                    if (last_track_ts_ns > 0 && df.monotonic_ts_ns > last_track_ts_ns) {
                        dt_sec = static_cast<float>(
                            static_cast<double>(df.monotonic_ts_ns - last_track_ts_ns) / 1e9);
                        dt_sec = std::clamp(dt_sec, 0.001F, 0.25F);
                    }
                    last_track_ts_ns = df.monotonic_ts_ns;

                    float gmc_dx = 0.0F;
                    float gmc_dy = 0.0F;
                    if (need_gmc && !pixel_vf->cpu_pixels().empty()) {
                        aiyolo::vision::GmcLumaGrid cur_grid;
                        if (aiyolo::vision::build_gmc_luma_grid(*pixel_vf, cur_grid)) {
                            if (has_prev_gmc_grid) {
                                (void)aiyolo::vision::estimate_gmc_translation(prev_gmc_grid, cur_grid, gmc_dx, gmc_dy);
                            }
                            prev_gmc_grid = std::move(cur_grid);
                            has_prev_gmc_grid = true;
                        }
                    } else {
                        has_prev_gmc_grid = false;
                    }

                    std::vector<aiyolo::vision::TrackObservation> obs;
                    obs.reserve(df.boxes.size());
                    for (const auto& b : df.boxes) {
                        std::vector<float> feat;
                        if (need_app && !pixel_vf->cpu_pixels().empty()) {
                            feat = aiyolo::vision::extract_hsv_appearance_feat(*pixel_vf, b);
                        }
                        obs.push_back(aiyolo::vision::TrackObservation{b, std::move(feat)});
                    }
                    // R13: 内部允许低分观测续轨，但最终展示结果仍独立执行 display_conf_threshold
                    const auto tracked = tracker.update(obs, dt_sec, gmc_dx, gmc_dy);
                    df.boxes = aiyolo::vision::filter_tracked_boxes_for_display(tracked, rcfg.display_conf_threshold);
                } else {
                    df.boxes = aiyolo::vision::filter_tracked_boxes_for_display(df.boxes, rcfg.display_conf_threshold);
                }

                if (need_preview && !pixel_vf->cpu_pixels().empty()) {
                    do_preview_render = true;
                    preview_fid = df.frame_id;
                    preview_gen = df.signal_generation;
                    preview_src_w = df.source_width;
                    preview_src_h = df.source_height;
                    preview_crop_roi =
                        (df.roi_px.width > 0 && df.roi_px.height > 0)
                            ? df.roi_px
                            : aiyolo::vision::RoiRect{0, 0, pixel_vf->width, pixel_vf->height};
                    preview_boxes = df.boxes;
                }
                df.vision_instance_id = vision_instance_id;
                df.model_id = loaded_model_id;
                df.model_sha256 = loaded_model_sha256;
                df.model_manifest_sha256 = loaded_model_manifest_sha256;
                if (rcfg.preview_enabled && debug_until_ms > now_steady_ms()) {
                    decision_crop = crop;
                } else {
                    decision_crop.reset();
                    pinned_crop.reset();
                }
                latest_frame = std::move(df);
            }

            // R03 + 高性能无锁预览：在 state_mu 之外完成 ROI 裁剪转码，避免阻塞其他 2 颗 NPU 核心并行推理！
            if (do_preview_render) {
                int out_w = 0, out_h = 0;
                std::vector<std::uint8_t> rgb;
                if (crop && crop->w == preview_crop_roi.width && crop->h == preview_crop_roi.height &&
                    crop->w <= prev_w && crop->h <= prev_h) {
                    out_w = crop->w;
                    out_h = crop->h;
                    rgb = crop->rgb;
                }
                if (!rgb.empty() || aiyolo::vision::render_preview_roi_rgb24(*pixel_vf, preview_crop_roi, prev_w, prev_h, out_w, out_h, rgb)) {
                    std::lock_guard<std::mutex> lk(state_mu);
                    if (epoch == active_epoch.load() && signal_locked && rcfg.preview_enabled &&
                        preview_fid >= latest_preview.frame_id) {
                        latest_preview.valid = true;
                        latest_preview.frame_id = preview_fid;
                        latest_preview.signal_generation = preview_gen;
                        latest_preview.width = out_w;
                        latest_preview.height = out_h;
                        latest_preview.source_width = preview_src_w;
                        latest_preview.source_height = preview_src_h;
                        latest_preview.roi_px = preview_crop_roi;
                        latest_preview.boxes = std::move(preview_boxes);
                        latest_preview.rgb24 = std::move(rgb);
                        preview_fps.tick();
                    }
                }
            }
        });

    auto sync_loaded_model_snapshot = [&](const std::optional<aiyolo::vision::ModelSpec>& spec_opt, bool ready) {
        pool_ready.store(ready, std::memory_order_release);
        std::lock_guard<std::mutex> lk(state_mu);
        car_class = -1;
        car_owner.clear();
        car_until = 0;
        car_filter = false;
        if (ready && spec_opt.has_value()) {
            for (std::size_t i = 0; i < spec_opt->classes.size(); ++i) {
                const auto name = aiyolo::vision::to_lower_ascii_str(spec_opt->classes[i]);
                if (name == "car" || name == "汽车" || name == "小汽车") {
                    car_class = static_cast<int>(i);
                    break;
                }
            }
            loaded_model_id = spec_opt->id;
            loaded_model_sha256 = spec_opt->sha256;
            loaded_model_manifest_sha256 = spec_opt->manifest_sha256;
            loaded_model_input_w = spec_opt->input_width;
            loaded_model_input_h = spec_opt->input_height;
            rcfg.active_model_id = spec_opt->id;
            rcfg.active_model_sha256 = spec_opt->sha256;
            rcfg.active_model_manifest_sha256 = spec_opt->manifest_sha256;
        } else {
            loaded_model_id.clear();
            loaded_model_sha256.clear();
            loaded_model_manifest_sha256.clear();
            loaded_model_input_w = 0;
            loaded_model_input_h = 0;
        }
    };

    auto unload_model_sync = [&]() {
        std::lock_guard<std::mutex> plk(pipeline_mu);
        active_epoch.fetch_add(1);
        pool_ready.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            clear_stale_outputs_locked();
        }
        pool.stop();
        loaded_model_sig.clear();
        last_good_spec.reset();
        sync_loaded_model_snapshot(std::nullopt, false);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            rcfg.active_model_id.clear();
            rcfg.active_model_sha256.clear();
            rcfg.active_model_manifest_sha256.clear();
        }
    };

    auto apply_model_switch_sync = [&](const std::string& target_model_id,
                                       const std::string& expected_sha256,
                                       const std::string& expected_manifest_sha256,
                                       const LoadedRuntimeConfig& next_cfg,
                                       bool force_trial,
                                       bool for_switch_candidate,
                                       std::string& out_err,
                                       bool& rolled_back,
                                       std::string& out_loaded_sha,
                                       std::string& out_loaded_msha) -> bool {
        std::lock_guard<std::mutex> plk(pipeline_mu);
        rolled_back = false;
        out_loaded_sha.clear();
        out_loaded_msha.clear();

        // T03/F05/F06/R05: 按完整版本 (weights_sha + manifest_sha) 精确定位不可变清单并校验磁盘真实权重
        aiyolo::vision::ModelSpec mspec;
        if (!aiyolo::vision::load_verified_model_spec(
                models_dir,
                target_model_id,
                expected_sha256,
                expected_manifest_sha256,
                for_switch_candidate,
                parse_core_mask(next_cfg.npu_core_mask),
                next_cfg.native_int8_postprocess,
                mspec,
                out_err)) {
            // 加载前校验即拒绝时未触碰旧运行池；若当前仍有已加载旧版则如实汇报仍在运行旧版
            if (pool_ready.load(std::memory_order_acquire) && last_good_spec.has_value()) {
                rolled_back = true;
            }
            return false;
        }

        const std::string want_sig = mspec.id + "|" + mspec.sha256 + "|" + mspec.manifest_sha256 + "|" +
                                     mspec.model_path + "|" + next_cfg.inference_mode + "|" +
                                     std::to_string(next_cfg.worker_threads) + "|" +
                                     next_cfg.npu_core_mask + "|" + next_cfg.out_of_order_policy + "|" +
                                     (next_cfg.native_int8_postprocess ? "1" : "0");
        if (!force_trial && want_sig == loaded_model_sig && pool_ready.load(std::memory_order_acquire)) {
            out_loaded_sha = mspec.sha256;
            out_loaded_msha = mspec.manifest_sha256;
            return true;
        }

        aiyolo::vision::InferencePoolConfig pcfg;
        pcfg.multi_core = (next_cfg.inference_mode == "multi_core");
        pcfg.worker_threads = pcfg.multi_core ? std::clamp(next_cfg.worker_threads, 1, 3) : 1;
        pcfg.ooo_policy = (next_cfg.out_of_order_policy == "reorder_strict")
                              ? aiyolo::vision::OutOfOrderPolicy::ReorderStrict
                              : aiyolo::vision::OutOfOrderPolicy::DropStale;

        // R05 & R11: 切换前推进 epoch 隔离旧回调并排空旧池（4GB 内存先释旧再载新，失败自动重装保留的旧文件）
        active_epoch.fetch_add(1);
        pool_ready.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            clear_stale_outputs_locked();
        }
        pool.stop();

        std::string perr;
        if (!pool.start(mspec, pcfg, perr, true)) {
            out_err = perr;
            if (last_good_spec.has_value() && std::filesystem::is_regular_file(last_good_spec->model_path)) {
                std::string rb_err;
                if (pool.start(*last_good_spec, last_good_pool_cfg, rb_err, false)) {
                    rolled_back = true;
                    sync_loaded_model_snapshot(last_good_spec, true);
                } else {
                    last_good_spec.reset();
                    loaded_model_sig.clear();
                    sync_loaded_model_snapshot(std::nullopt, false);
                }
            } else {
                last_good_spec.reset();
                loaded_model_sig.clear();
                sync_loaded_model_snapshot(std::nullopt, false);
            }
            std::lock_guard<std::mutex> lk(state_mu);
            last_error = "模型加载/试跑失败: " + out_err + (rolled_back ? "（已自动回退上一有效模型）" : "（未能恢复旧模型，当前空闲）");
            return false;
        }

        loaded_model_sig = want_sig;
        last_good_spec = mspec;
        last_good_pool_cfg = pcfg;
        out_loaded_sha = mspec.sha256;
        out_loaded_msha = mspec.manifest_sha256;
        sync_loaded_model_snapshot(last_good_spec, true);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            last_error.clear();
        }
        return true;
    };

    auto reload_pipeline_if_needed = [&]() {
        const bool output_changed = reload_loopout_requested.exchange(false);
        const bool full_reload = reload_requested.exchange(false);
        if (!full_reload && !output_changed) return;
        LoadedRuntimeConfig next_cfg;
        next_cfg.driver_match = driver_match;
        std::string lerr;
        if (!load_runtime_config(config_path, next_cfg, lerr)) {
            std::lock_guard<std::mutex> lk(state_mu);
            last_error = "加载配置失败: " + lerr;
            return;
        }
        // Releasing a display can require a modeset. Never wait under state_mu.
        loopout.configure(next_cfg.hdmi_loopout);
        if (!full_reload) {
            // A physical pause or a model conversion can override the persisted
            // detection preference. Never reset it for a display-only request.
            std::lock_guard<std::mutex> lk(state_mu);
            rcfg.hdmi_loopout = next_cfg.hdmi_loopout;
            if (make_capture_sig(rcfg) != applied_capture_sig) capture_reopen_requested.store(true);
            return;
        }
        const std::string want_cap_sig = make_capture_sig(next_cfg);
        bool gate_tightened = false;
        bool model_cleared_mismatch = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            const bool prev_req_edid = rcfg.require_first_boot_edid;
            const bool prev_det_enabled = detection_enabled.load();
            rcfg = next_cfg;
            detection_enabled.store(rcfg.detection_enabled);
            if (prev_det_enabled && !rcfg.detection_enabled) {
                // G05: 通过配置暂停检测时立即推进代次并整帧失效，避免暂停后继续返回旧 320x320 实测帧
                active_epoch.fetch_add(1);
                clear_stale_outputs_locked();
            }
            if (!rcfg.preview_enabled) {
                latest_preview.valid = false;
                latest_preview.rgb24.clear();
                latest_preview.boxes.clear();
                preview_fps.reset();
            }
            tracker.set_config(rcfg.tracker_cfg);
            if (!prev_req_edid && rcfg.require_first_boot_edid) {
                // E03/T05: 运行中重新开启首次 EDID 要求时，撤销本次放行与旧回读字段并强制重新核验
                edid_state.verified_this_boot = false;
                edid_state.capture_allowed = false;
                edid_state.gate_state = "waiting_hdmi_out_monitor";
                aiyolo::vision::clear_edid_live_readback(edid_state);
                gate_tightened = true;
            }
            if (next_cfg.active_model_id.empty() && !loaded_model_id.empty()) {
                model_cleared_mismatch = true;
                last_error = "配置文件 active_model_id 为空，与当前运行模型 (" + loaded_model_id + ") 不一致，已保持原运行模型待人工确认";
            }
        }
        if (gate_tightened || (!applied_capture_sig.empty() && want_cap_sig != applied_capture_sig)) {
            capture_reopen_requested.store(true);
        }
        if (!next_cfg.active_model_id.empty() && !model_cleared_mismatch) {
            std::string merr;
            std::string sha_out;
            std::string msha_out;
            bool rb = false;
            (void)apply_model_switch_sync(
                next_cfg.active_model_id,
                next_cfg.active_model_sha256,
                next_cfg.active_model_manifest_sha256,
                next_cfg,
                false,
                false,  // T03/F05/F06: 启动与热重载按配置已确认版本精确读取不可变 revisions/<msha> / confirmed_manifest
                merr,
                rb,
                sha_out,
                msha_out);
        }
    };

    // 启动本地受限 Unix Socket IPC 服务线程
    aiyolo::vision::VisionIpcServer ipc(socket_path);
    std::string ipc_err;
    const bool ipc_started = ipc.start(
        [&](const std::string& cmd) -> std::string {
            if (cmd.rfind("CAR_TEST ", 0) == 0) {
                std::istringstream args(cmd.substr(9));
                std::string id, op, extra;
                if (!(args >> id >> op) || (args >> extra) || id.size() != 32 ||
                    id.find_first_not_of("0123456789abcdef") != std::string::npos ||
                    (op != "renew" && op != "end")) return "{\"ok\":false}";
                std::lock_guard<std::mutex> lk(state_mu);
                const auto now = now_steady_ms();
                if (now < car_until && car_owner != id)
                    return "{\"ok\":false,\"error\":\"其他页面正在测试\"}";
                if (op == "end") {
                    car_owner.clear();
                    car_until = 0;
                    return "{\"ok\":true}";
                }
                if (car_class < 0 || !pool_ready.load() || !detection_enabled.load() || !signal_locked)
                    return "{\"ok\":false,\"error\":\"请确认 HDMI 已连接、检测已开启且当前模型包含 car 类别\"}";
                car_owner = id;
                car_until = now + 4000;
                return "{\"ok\":true,\"class_id\":" + std::to_string(car_class) + "}";
            }
            if (cmd == "STATUS") {
                std::string drv_match_copy;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    drv_match_copy = rcfg.driver_match;
                }
                const auto pstats = pool.stats();
                const std::string pool_err = pool.last_error();
                const std::string actual_core = pool.actual_core_mask_summary();
                const bool mask_applied = pool.core_mask_applied();
                const int active_workers = pool.active_worker_count();
                const auto hw = probe_vision_hardware(drv_match_copy);
                const auto hdmi = loopout.status();

                bool edid_busy = false;
                std::uint64_t active_req_id = 0;
                {
                    std::lock_guard<std::mutex> elk(edid_req_mu);
                    if (active_edid_job.has_value()) {
                        edid_busy = true;
                        active_req_id = active_edid_job->req_id;
                    }
                }

                std::lock_guard<std::mutex> lk(state_mu);
                // R4 附加检查：若此前存在强杀后未确认退出的子进程组，持续复核其是否已彻底清零
                if (edid_state.subprocess_stuck &&
                    aiyolo::vision::check_and_reap_stuck_pgroup(edid_state.stuck_pgid)) {
                    edid_state.subprocess_stuck = false;
                    edid_state.stuck_pgid = 0;
                    if (edid_state.gate_state == "subprocess_stuck_busy") {
                        edid_state.gate_state = "write_failed";
                    }
                }
                const bool eff_edid_busy = edid_busy || edid_state.subprocess_stuck;
                const auto lock_view = tracker.lock_status();
                const std::string eff_err = !last_error.empty() ? last_error : pool_err;
                const bool ready_now = pool_ready.load(std::memory_order_acquire);
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(2);
                oss << "{\"running\":true"
                    << ",\"car_test_active\":" << (car_filter && now_steady_ms() < car_until ? "true" : "false")
                    << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\""
                    << ",\"signal_locked\":" << (signal_locked ? "true" : "false")
                    << ",\"signal_generation\":" << counters.signal_generation
                    << ",\"input_timing\":\"" << json_esc(input_timing) << "\""
                    << ",\"pixel_format\":\"" << json_esc(pixel_format) << "\""
                    << ",\"capture_fps\":" << cap_fps.fps()
                    << ",\"hdmi_loopout\":{\"enabled\":" << (hdmi.enabled ? "true" : "false")
                    << ",\"supported\":" << (hdmi.supported ? "true" : "false")
                    << ",\"state\":\"" << json_esc(hdmi.state) << "\""
                    << ",\"connector\":\"" << json_esc(hdmi.connector) << "\""
                    << ",\"mode\":\"" << json_esc(hdmi.mode) << "\""
                    << ",\"path\":\"" << json_esc(hdmi.path) << "\""
                    << ",\"fps\":" << hdmi.fps
                    << ",\"displayed_frames\":" << hdmi.displayed_frames
                    << ",\"dropped_frames\":" << hdmi.dropped_frames
                    << ",\"last_error\":\"" << json_esc(hdmi.last_error) << "\"}"
                    << ",\"infer_fps\":" << infer_fps.fps()
                    << ",\"preview_fps\":" << preview_fps.fps()
                    << ",\"driver_dropped_frames\":" << counters.driver_dropped_frames
                    << ",\"infer_skipped_frames\":" << (pstats.overwritten_pending + pstats.stale_dropped)
                    << ",\"infer_error_count\":" << pstats.errors
                    << ",\"preview_dropped_frames\":" << counters.preview_dropped_frames
                    << ",\"preprocess_path\":\"" << json_esc(active_preprocess_path) << "\""
                    << ",\"inference_mode\":\"" << json_esc(rcfg.inference_mode) << "\""
                    << ",\"worker_threads\":" << rcfg.worker_threads
                    << ",\"desired_worker_threads\":" << ((rcfg.inference_mode == "multi_core") ? rcfg.worker_threads : 1)
                    << ",\"actual_worker_threads\":" << active_workers
                    << ",\"npu_core_mask\":\"" << json_esc(rcfg.npu_core_mask) << "\""
                    << ",\"desired_npu_core_mask\":\"" << aiyolo::vision::requested_core_summary(
                        rcfg.inference_mode == "multi_core" ? rcfg.worker_threads : 1,
                        parse_core_mask(rcfg.npu_core_mask)) << "\""
                    << ",\"actual_npu_core_mask\":\"" << json_esc(actual_core) << "\""
                    << ",\"core_mask_applied\":" << (mask_applied ? "true" : "false")
                    << ",\"desired_buffer_count\":" << desired_buffer_count
                    << ",\"actual_buffer_count\":" << actual_buffer_count
                    << ",\"out_of_order_policy\":\"" << json_esc(rcfg.out_of_order_policy) << "\""
                    << ",\"active_model_id\":\"" << json_esc(loaded_model_id) << "\""
                    << ",\"active_model_sha256\":\"" << json_esc(loaded_model_sha256) << "\""
                    << ",\"active_model_manifest_sha256\":\"" << json_esc(loaded_model_manifest_sha256) << "\""
                    << ",\"switch_in_progress\":" << (switch_in_progress.load(std::memory_order_acquire) ? "true" : "false")
                    << ",\"last_switch_op_id\":\"" << json_esc(last_switch_op_id) << "\""
                    << ",\"last_switch_outcome\":\"" << json_esc(last_switch_outcome) << "\""
                    << ",\"model_loaded\":" << (ready_now ? "true" : "false")
                    << ",\"model_input_width\":" << loaded_model_input_w
                    << ",\"model_input_height\":" << loaded_model_input_h
                    << ",\"detection_enabled\":" << (detection_enabled.load() ? "true" : "false")
                    << ",\"locked_track_id\":" << lock_view.track_id
                    << ",\"lock_state\":\"" << lock_state_str(lock_view.lock_state) << "\""
                    << ",\"edid_provisioned\":" << (edid_state.capture_allowed ? "true" : "false")
                    << ",\"edid_bound_on_disk\":" << (edid_state.bound_on_disk ? "true" : "false")
                    << ",\"edid_verified_this_boot\":" << (edid_state.verified_this_boot ? "true" : "false")
                    << ",\"edid_auto_rebind_paused\":" << (edid_state.auto_rebind_paused ? "true" : "false")
                    << ",\"capture_allowed\":" << (edid_state.capture_allowed ? "true" : "false")
                    << ",\"edid_gate_state\":\"" << json_esc(edid_state.gate_state) << "\""
                    << ",\"edid_active_rev_id\":\"" << json_esc(edid_state.active_rev_id) << "\""
                    << ",\"edid_readback_sha256\":\"" << json_esc(edid_state.readback_sha256) << "\""
                    << ",\"edid_readback_bytes\":" << edid_state.readback_bytes
                    << ",\"edid_readback_node\":\"" << json_esc(edid_state.readback_node) << "\""
                    << ",\"edid_busy\":" << (eff_edid_busy ? "true" : "false")
                    << ",\"edid_subprocess_stuck\":" << (edid_state.subprocess_stuck ? "true" : "false")
                    << ",\"edid_active_req_id\":" << active_req_id
                    << ",\"edid_last_error\":\"" << json_esc(edid_state.last_error) << "\""
                    << ",\"hardware\":{\"rknpu_present\":" << (hw.rknpu_present ? "true" : "false")
                    << ",\"rknpu_accessible\":" << (hw.rknpu_accessible ? "true" : "false")
                    << ",\"rknpu_node\":\"" << json_esc(hw.rknpu_node) << "\""
                    << ",\"rga_present\":" << (hw.rga_present ? "true" : "false")
                    << ",\"rga_accessible\":" << (hw.rga_accessible ? "true" : "false")
                    << ",\"python3_present\":" << (hw.python3_present ? "true" : "false")
                    << ",\"v4l2_ctl_present\":" << (hw.v4l2_ctl_present ? "true" : "false")
                    << ",\"hdmirx_node_count\":" << hw.hdmirx_nodes.size()
                    << ",\"hdmirx_first\":\"" << json_esc(hw.hdmirx_nodes.empty() ? "" : hw.hdmirx_nodes.front()) << "\"}"
                    << ",\"last_error\":\"" << json_esc(eff_err) << "\"}";
                return oss.str();
            }
            if (cmd == "DECISION_CLEAR") {
                std::lock_guard<std::mutex> lk(state_mu);
                debug_until_ms = 0;
                pinned_crop.reset();
                decision_crop.reset();
                return "{\"ok\":true}";
            }
            if (cmd == "DECISION_JPEG") {
#ifdef AIYOLO_WITH_TURBOJPEG
                std::shared_ptr<DecisionCrop> shot;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    if (!rcfg.preview_enabled || !signal_locked || debug_until_ms <= now_steady_ms()) return "{}";
                    shot = std::move(pinned_crop);
                }
                if (!shot) return "{}";
                TurboJpegCache encoder;
                std::string jpeg;
                if (!encoder.encode_b64(shot->id, shot->rgb.data(), shot->w, shot->h, 92, jpeg)) return "{}";
                std::ostringstream out;
                out << "{\"frame_id\":" << shot->id << ",\"signal_generation\":" << shot->generation
                    << ",\"monotonic_ts_ns\":" << shot->captured_ns
                    << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id)
                    << "\",\"jpeg_b64\":\"" << jpeg << "\"}";
                return out.str();
#else
                return "{}";
#endif
            }
            if (cmd == "LATEST_FRAME" || cmd == "DECISION_FRAME") {
                std::lock_guard<std::mutex> lk(state_mu);
                const bool ready_now = pool_ready.load(std::memory_order_acquire);
                const bool switching_now = switch_in_progress.load(std::memory_order_acquire);
                if (cmd == "DECISION_FRAME") {
                    debug_until_ms = now_steady_ms() + 250;
                    pinned_crop = rcfg.preview_enabled ? decision_crop : nullptr;
                }
                const bool valid_live =
                    signal_locked && detection_enabled.load() && ready_now && !switching_now &&
                    latest_frame.frame_id > 0 &&
                    latest_frame.signal_generation == counters.signal_generation &&
                    latest_frame.vision_instance_id == vision_instance_id &&
                    !loaded_model_id.empty() &&
                    latest_frame.model_id == loaded_model_id &&
                    latest_frame.model_sha256 == loaded_model_sha256 &&
                    latest_frame.model_manifest_sha256 == loaded_model_manifest_sha256;
                if (!valid_live) {
                    return aiyolo::vision::serialize_detection_frame_json(make_invalidated_frame_locked());
                }
                return aiyolo::vision::serialize_detection_frame_json(latest_frame);
            }
            if (cmd == "PREVIEW_JPEG" || cmd.rfind("PREVIEW_JPEG ", 0) == 0) {
#ifdef AIYOLO_WITH_TURBOJPEG
                int req_quality = 72;
                std::uint64_t since_fid = 0;
                if (cmd.size() > 13) {
                    std::istringstream iss(cmd.substr(13));
                    iss >> req_quality >> since_fid;
                    req_quality = std::clamp(req_quality, 30, 95);
                }
                BoundPreviewFrame snap;
                bool locked_now = false;
                std::uint64_t gen_now = 0;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    locked_now = signal_locked;
                    gen_now = counters.signal_generation;
                    if (!rcfg.preview_enabled) {
                        std::ostringstream oss;
                        oss << "{\"locked\":" << (locked_now ? "true" : "false")
                            << ",\"signal_generation\":" << gen_now
                            << ",\"has_frame\":false,\"preview_disabled\":true}";
                        return oss.str();
                    }
                    last_preview_viewer_ms.store(now_steady_ms());
                    if (!signal_locked || !latest_preview.valid || latest_preview.rgb24.empty()) {
                        std::ostringstream oss;
                        oss << "{\"locked\":" << (locked_now ? "true" : "false")
                            << ",\"signal_generation\":" << gen_now
                            << ",\"has_frame\":false}";
                        return oss.str();
                    }
                    if (since_fid > 0 && latest_preview.frame_id == since_fid) {
                        std::ostringstream oss;
                        oss << "{\"locked\":true,\"has_frame\":true,\"unchanged\":true,\"frame_id\":"
                            << latest_preview.frame_id << "}";
                        return oss.str();
                    }
                    snap = latest_preview;
                }
                const bool is_cropped =
                    snap.roi_px.width > 0 && snap.roi_px.height > 0 &&
                    (snap.roi_px.x > 0 || snap.roi_px.y > 0 ||
                     snap.roi_px.width < snap.source_width ||
                     snap.roi_px.height < snap.source_height);
                draw_boxes_on_rgb24(
                    snap.rgb24,
                    snap.width,
                    snap.height,
                    snap.source_width,
                    snap.source_height,
                    snap.roi_px,
                    is_cropped,
                    snap.boxes);
                static TurboJpegCache tj_cache;
                std::string jpeg_b64;
                if (!tj_cache.encode_b64(
                        snap.frame_id,
                        snap.rgb24.data(),
                        snap.width,
                        snap.height,
                        req_quality,
                        jpeg_b64)) {
                    return "{\"locked\":true,\"has_frame\":false,\"error\":\"turbojpeg encode failed\"}";
                }
                std::ostringstream oss;
                oss << "{\"locked\":true,\"has_frame\":true,\"unchanged\":false"
                    << ",\"frame_id\":" << snap.frame_id
                    << ",\"signal_generation\":" << snap.signal_generation
                    << ",\"width\":" << snap.width
                    << ",\"height\":" << snap.height
                    << ",\"jpeg_b64\":\"" << jpeg_b64 << "\"}";
                return oss.str();
#else
                return "{\"unsupported\":true}";
#endif
            }
            if (cmd == "PREVIEW_SNAPSHOT") {
                std::lock_guard<std::mutex> lk(state_mu);
                if (!rcfg.preview_enabled) {
                    std::ostringstream oss;
                    oss << "{\"locked\":" << (signal_locked ? "true" : "false")
                        << ",\"signal_generation\":" << counters.signal_generation
                        << ",\"has_frame\":false,\"preview_disabled\":true}";
                    return oss.str();
                }
                last_preview_viewer_ms.store(now_steady_ms());
                if (!signal_locked || !latest_preview.valid || latest_preview.rgb24.empty()) {
                    std::ostringstream oss;
                    oss << "{\"locked\":" << (signal_locked ? "true" : "false")
                        << ",\"signal_generation\":" << counters.signal_generation
                        << ",\"has_frame\":false}";
                    return oss.str();
                }
                const bool is_cropped =
                    latest_preview.roi_px.width > 0 && latest_preview.roi_px.height > 0 &&
                    (latest_preview.roi_px.x > 0 || latest_preview.roi_px.y > 0 ||
                     latest_preview.roi_px.width < latest_preview.source_width ||
                     latest_preview.roi_px.height < latest_preview.source_height);
                std::ostringstream oss;
                oss << "{\"locked\":true,\"has_frame\":true"
                    << ",\"preview_cropped\":" << (is_cropped ? "true" : "false")
                    << ",\"frame_id\":" << latest_preview.frame_id
                    << ",\"signal_generation\":" << latest_preview.signal_generation
                    << ",\"width\":" << latest_preview.width
                    << ",\"height\":" << latest_preview.height
                    << ",\"source_width\":" << latest_preview.source_width
                    << ",\"source_height\":" << latest_preview.source_height
                    << ",\"roi_px\":{\"x\":" << latest_preview.roi_px.x
                    << ",\"y\":" << latest_preview.roi_px.y
                    << ",\"width\":" << latest_preview.roi_px.width
                    << ",\"height\":" << latest_preview.roi_px.height << "}"
                    << ",\"boxes\":[";
                for (std::size_t i = 0; i < latest_preview.boxes.size(); ++i) {
                    const auto& b = latest_preview.boxes[i];
                    if (i > 0) oss << ",";
                    oss << "{\"x1\":" << b.x1 << ",\"y1\":" << b.y1
                        << ",\"x2\":" << b.x2 << ",\"y2\":" << b.y2
                        << ",\"score\":" << b.score << ",\"class_id\":" << b.class_id
                        << ",\"class_name\":\"" << json_esc(b.class_name) << "\""
                        << ",\"track_id\":" << b.track_id
                        << ",\"is_locked_target\":" << (b.is_locked_target ? "true" : "false")
                        << ",\"is_predicted\":" << (b.is_predicted ? "true" : "false") << "}";
                }
                oss << "],\"rgb24_b64\":\""
                    << base64_encode(latest_preview.rgb24.data(), latest_preview.rgb24.size()) << "\"}";
                return oss.str();
            }
            if (cmd == "RELOAD_HDMI_LOOPOUT") {
                reload_loopout_requested.store(true);
                return "{\"ok\":true}";
            }
            if (cmd == "RELOAD_CONFIG") {
                reload_requested.store(true);
                return "{\"ok\":true}";
            }
            if (cmd == "UNLOAD_MODEL" || cmd.rfind("UNLOAD_MODEL ", 0) == 0) {
                // F04/G03/G04: 首次激活持久化失败或补偿回退时，支持携带 op_id 显式卸载并回显实例与操作凭证
                std::string op_id;
                if (cmd.size() > 13) {
                    std::istringstream iss(cmd.substr(13));
                    iss >> op_id;
                }
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    if (!op_id.empty()) last_switch_op_id = op_id;
                    last_switch_outcome = "running";
                }
                switch_in_progress.store(true, std::memory_order_release);
                unload_model_sync();
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    last_switch_outcome = "succeeded";
                }
                switch_in_progress.store(false, std::memory_order_release);
                std::ostringstream oss;
                oss << "{\"ok\":true,\"model_loaded\":false"
                    << ",\"active_model_id\":\"\",\"active_model_sha256\":\"\",\"active_model_manifest_sha256\":\"\""
                    << ",\"op_id\":\"" << json_esc(op_id) << "\""
                    << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\"}";
                return oss.str();
            }
            if (cmd.rfind("SWITCH_MODEL ", 0) == 0) {
                std::istringstream iss(cmd.substr(13));
                std::string mid;
                std::string expected_sha;
                std::string expected_msha;
                std::string op_id;
                iss >> mid >> expected_sha >> expected_msha >> op_id;
                if (expected_msha == "-") expected_msha.clear();
                if (mid.empty()) {
                    return "{\"ok\":false,\"rolled_back\":false,\"error\":\"missing model_id\"}";
                }
                LoadedRuntimeConfig cur_cfg;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    cur_cfg = rcfg;
                    if (!op_id.empty()) last_switch_op_id = op_id;
                    last_switch_outcome = "running";
                }
                switch_in_progress.store(true, std::memory_order_release);
                std::string merr;
                std::string loaded_sha;
                std::string loaded_msha;
                bool rb = false;
                const bool sw_ok = apply_model_switch_sync(
                    mid, expected_sha, expected_msha, cur_cfg, true, true, merr, rb, loaded_sha, loaded_msha);
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    last_switch_outcome = sw_ok ? "succeeded" : "failed";
                }
                switch_in_progress.store(false, std::memory_order_release);
                if (!sw_ok) {
                    std::string cur_id, cur_sha, cur_msha;
                    bool cur_loaded = pool_ready.load(std::memory_order_acquire);
                    {
                        std::lock_guard<std::mutex> lk(state_mu);
                        cur_id = loaded_model_id;
                        cur_sha = loaded_model_sha256;
                        cur_msha = loaded_model_manifest_sha256;
                    }
                    std::ostringstream oss;
                    oss << "{\"ok\":false,\"rolled_back\":" << (rb ? "true" : "false")
                        << ",\"model_loaded\":" << (cur_loaded ? "true" : "false")
                        << ",\"active_model_id\":\"" << json_esc(cur_id) << "\""
                        << ",\"active_model_sha256\":\"" << json_esc(cur_sha) << "\""
                        << ",\"active_model_manifest_sha256\":\"" << json_esc(cur_msha) << "\""
                        << ",\"op_id\":\"" << json_esc(op_id) << "\""
                        << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\""
                        << ",\"error\":\"" << json_esc(merr) << "\"}";
                    return oss.str();
                }
                std::ostringstream oss;
                oss << "{\"ok\":true,\"status\":\"active\",\"model_loaded\":true"
                    << ",\"active_model_id\":\"" << json_esc(mid) << "\""
                    << ",\"active_model_sha256\":\"" << json_esc(loaded_sha) << "\""
                    << ",\"active_model_manifest_sha256\":\"" << json_esc(loaded_msha) << "\""
                    << ",\"op_id\":\"" << json_esc(op_id) << "\""
                    << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\"}";
                return oss.str();
            }
            if (cmd.rfind("LOCK_TRACK ", 0) == 0) {
                const std::int64_t tid = std::strtoll(cmd.substr(11).c_str(), nullptr, 10);
                std::lock_guard<std::mutex> lk(state_mu);
                if (tid <= 0) {
                    tracker.unlock();
                } else {
                    tracker.lock_target(tid);
                }
                const auto v = tracker.lock_status();
                return std::string("{\"ok\":true,\"locked_track_id\":") + std::to_string(v.track_id) +
                       ",\"lock_state\":\"" + lock_state_str(v.lock_state) + "\"}";
            }
            if (cmd == "PAUSE") {
                active_epoch.fetch_add(1);
                detection_enabled.store(false);
                std::lock_guard<std::mutex> lk(state_mu);
                clear_stale_outputs_locked();
                return "{\"ok\":true,\"detection_enabled\":false}";
            }
            if (cmd == "RESUME") {
                active_epoch.fetch_add(1);
                detection_enabled.store(true);
                return "{\"ok\":true,\"detection_enabled\":true}";
            }
            if (cmd == "TOGGLE") {
                active_epoch.fetch_add(1);
                const bool next = !detection_enabled.load();
                detection_enabled.store(next);
                if (!next) {
                    std::lock_guard<std::mutex> lk(state_mu);
                    clear_stale_outputs_locked();
                }
                return std::string("{\"ok\":true,\"detection_enabled\":") + (next ? "true" : "false") + "}";
            }
            if (cmd == "EDID_PROVISION" || cmd.rfind("EDID_PROVISION ", 0) == 0 ||
                cmd == "EDID_APPLY" || cmd.rfind("EDID_APPLY ", 0) == 0 ||
                cmd == "EDID_RESTORE") {
                std::string op = cmd;
                std::string connector;
                std::string candidate_id;
                std::string expected_sha;
                std::string mode;
                int expected_bytes = 0;
                if (cmd.rfind("EDID_PROVISION ", 0) == 0) {
                    op = "EDID_PROVISION";
                    std::istringstream iss(cmd.substr(15));
                    iss >> connector;
                    if (!connector.empty() && !is_valid_connector_token(connector)) {
                        return "{\"ok\":false,\"error\":\"invalid HDMI OUT connector name\"}";
                    }
                } else if (cmd == "EDID_APPLY") {
                    return "{\"ok\":false,\"error\":\"EDID_APPLY requires candidate_id and 64-char sha256\"}";
                } else if (cmd.rfind("EDID_APPLY ", 0) == 0) {
                    op = "EDID_APPLY";
                    std::istringstream iss(cmd.substr(11));
                    std::string conn_tok;
                    std::string mode_tok;
                    iss >> candidate_id >> expected_sha >> conn_tok >> mode_tok >> expected_bytes;
                    expected_sha = aiyolo::vision::to_lower_ascii_str(expected_sha);
                    if (!is_valid_candidate_id_token(candidate_id) ||
                        !aiyolo::vision::is_valid_sha256_hex_str(expected_sha)) {
                        return "{\"ok\":false,\"error\":\"EDID_APPLY invalid candidate_id or 64-char sha256\"}";
                    }
                    if (!conn_tok.empty() && conn_tok != "-") {
                        if (!is_valid_connector_token(conn_tok)) {
                            return "{\"ok\":false,\"error\":\"EDID_APPLY invalid connector token\"}";
                        }
                        connector = conn_tok;
                    }
                    if (!mode_tok.empty() && mode_tok != "-") {
                        if (mode_tok != "exact" && mode_tok != "safe_clamp") {
                            return "{\"ok\":false,\"error\":\"EDID_APPLY invalid mode token\"}";
                        }
                        mode = mode_tok;
                    }
                    if (expected_bytes != 0 && (expected_bytes < 128 || expected_bytes > 512 || expected_bytes % 128 != 0)) {
                        return "{\"ok\":false,\"error\":\"EDID_APPLY invalid expected_bytes\"}";
                    }
                }
                // R4 附加检查：若前次 EDID 子进程强杀后仍滞留未退出，拒绝一切新 EDID 写入！
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    if (edid_state.subprocess_stuck) {
                        if (aiyolo::vision::check_and_reap_stuck_pgroup(edid_state.stuck_pgid)) {
                            edid_state.subprocess_stuck = false;
                            edid_state.stuck_pgid = 0;
                        } else {
                            std::ostringstream oss;
                            oss << "{\"ok\":false,\"busy\":true,\"subprocess_still_alive\":true"
                                << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\""
                                << ",\"error\":\"上一 EDID 子进程强杀后仍未确认退出，已锁定硬件并禁止并发新写入\"}";
                            return oss.str();
                        }
                    }
                }
                std::lock_guard<std::mutex> elk(edid_req_mu);
                if (active_edid_job.has_value()) {
                    std::ostringstream oss;
                    oss << "{\"ok\":false,\"busy\":true,\"active_req_id\":" << active_edid_job->req_id
                        << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\""
                        << ",\"error\":\"已有正在执行的 EDID 硬件操作，请等待完成后再试\"}";
                    return oss.str();
                }
                EdidJobRecord job;
                job.req_id = next_edid_req_id++;
                job.op = op;
                job.connector = connector;
                job.candidate_id = candidate_id;
                job.expected_sha256 = expected_sha;
                job.mode = mode;
                job.expected_bytes = expected_bytes;
                job.state = "queued";
                job.created_ms = now_steady_ms();
                active_edid_job = job;
                edid_jobs[job.req_id] = job;
                while (edid_jobs.size() > 32U) {
                    edid_jobs.erase(edid_jobs.begin());
                }
                capture_reopen_requested.store(true);
                std::ostringstream oss;
                oss << "{\"ok\":true,\"accepted\":true,\"req_id\":" << job.req_id
                    << ",\"op\":\"" << json_esc(job.op) << "\""
                    << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\""
                    << ",\"state\":\"queued\"}";
                return oss.str();
            }
            if (cmd.rfind("EDID_JOB ", 0) == 0) {
                const std::uint64_t qid = std::strtoull(cmd.substr(9).c_str(), nullptr, 10);
                std::lock_guard<std::mutex> elk(edid_req_mu);
                const auto it = edid_jobs.find(qid);
                if (it == edid_jobs.end()) {
                    return std::string("{\"ok\":false,\"found\":false,\"vision_instance_id\":\"") +
                           json_esc(vision_instance_id) + "\",\"error\":\"unknown edid req_id\"}";
                }
                const auto& job = it->second;
                const bool done = (job.state == "completed" || job.state == "failed");
                std::ostringstream oss;
                oss << "{\"ok\":true,\"found\":true,\"req_id\":" << job.req_id
                    << ",\"op\":\"" << json_esc(job.op) << "\""
                    << ",\"vision_instance_id\":\"" << json_esc(vision_instance_id) << "\""
                    << ",\"state\":\"" << json_esc(job.state) << "\""
                    << ",\"done\":" << (done ? "true" : "false")
                    << ",\"exit_code\":" << job.exit_code;
                if (done) {
                    const std::string& rj = job.reply_json;
                    if (!rj.empty() && rj.front() == '{' && rj.back() == '}') {
                        oss << ",\"result\":" << rj;
                    } else {
                        oss << ",\"result\":{\"ok\":false,\"error\":\"" << json_esc(rj) << "\"}";
                    }
                }
                oss << "}";
                return oss.str();
            }
            return "{\"error\":\"unknown command\"}";
        },
        ipc_err);

    std::thread ipc_thread;
    if (ipc_started) {
        ipc_thread = std::thread([&]() {
            while (g_running.load()) {
                ipc.poll_once(100);
            }
        });
    } else {
        std::cerr << "[aiyolo-vision] IPC server not started (" << ipc_err << ")\n";
    }

    auto process_pending_edid_request = [&]() {
        EdidJobRecord job;
        {
            std::lock_guard<std::mutex> elk(edid_req_mu);
            if (!active_edid_job.has_value() || active_edid_job->state != "queued") return;
            active_edid_job->state = "running";
            edid_jobs[active_edid_job->req_id].state = "running";
            job = *active_edid_job;
        }

        // F01/E03/T05: 进入操作前捕获已验证旧版 A 快照，并立即撤销本次放行与旧回读证明（此时采集已关闭、租约已排空）
        bool req_fb_now = true;
        aiyolo::vision::EdidRuntimeState cur_edid_copy;
        aiyolo::vision::EdidPrevVerifiedSnapshot prev_a;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            req_fb_now = rcfg.require_first_boot_edid;
            if (edid_state.verified_this_boot && !edid_state.active_rev_id.empty() &&
                aiyolo::vision::is_valid_sha256_hex_str(edid_state.readback_sha256) &&
                aiyolo::vision::is_valid_edid_byte_length(edid_state.readback_bytes)) {
                prev_a.valid = true;
                prev_a.first_boot_bound = edid_state.bound_on_disk;
                prev_a.rev_id = edid_state.active_rev_id;
                prev_a.sha256 = edid_state.readback_sha256;
                prev_a.bytes = edid_state.readback_bytes;
                prev_a.node = edid_state.readback_node;
            }
            edid_state.verified_this_boot = false;
            edid_state.capture_allowed = false;
            aiyolo::vision::clear_edid_live_readback(edid_state);
            edid_state.gate_state = "busy_writing";
            cur_edid_copy = edid_state;
            signal_locked = false;
            input_timing = "正在执行 EDID 硬件写入与回读校验...";
            clear_stale_outputs_locked();
            cap_fps.reset();
        }

        std::vector<std::string> args;
        if (job.op == "EDID_PROVISION") {
            args = {"provision-first-boot", "--state-dir", edid_dir};
            if (!job.connector.empty()) {
                args.push_back("--connector");
                args.push_back(job.connector);
            }
        } else if (job.op == "EDID_APPLY") {
            args = {"apply", "--state-dir", edid_dir, "--allow-write",
                    "--candidate-id", job.candidate_id,
                    "--expected-sha256", job.expected_sha256};
            if (!job.connector.empty()) {
                args.push_back("--expected-connector");
                args.push_back(job.connector);
            }
            if (!job.mode.empty()) {
                args.push_back("--expected-mode");
                args.push_back(job.mode);
            }
            if (job.expected_bytes > 0) {
                args.push_back("--expected-bytes");
                args.push_back(std::to_string(job.expected_bytes));
            }
            if (req_fb_now) {
                args.push_back("--require-first-boot");
            }
        } else {
            args = {"restore", "--state-dir", edid_dir};
        }

        const auto sub = run_edid_helper_ex(edid_script, args, 25);

        // F01: 唯一统一裁决点同时决定任务终态 (job_ok)、活动版本与采集许可，彻底消除 job=failed 却 capture_allowed=true
        aiyolo::vision::EdidRequestSpec req_spec;
        req_spec.op = job.op;
        req_spec.expected_sha256 = job.expected_sha256;
        req_spec.expected_bytes = job.expected_bytes;
        req_spec.require_first_boot_edid = req_fb_now;
        const auto decision = aiyolo::vision::evaluate_edid_outcome(
            req_spec,
            sub.exit_code,
            sub.stdout_out,
            cur_edid_copy,
            prev_a,
            sub.subprocess_still_alive,
            sub.stuck_pgid);

        {
            std::lock_guard<std::mutex> lk(state_mu);
            edid_state = decision.next_state;
            if (decision.job_ok && job.op != "EDID_RESTORE") {
                last_error.clear();
            } else if (!decision.effective_error.empty()) {
                last_error = decision.effective_error;
            }
        }

        {
            std::lock_guard<std::mutex> elk(edid_req_mu);
            auto it = edid_jobs.find(job.req_id);
            if (it != edid_jobs.end()) {
                it->second.state = decision.job_ok ? "completed" : "failed";
                it->second.exit_code = sub.exit_code;
                it->second.reply_json = decision.sanitized_reply_json;
                it->second.finished_ms = now_steady_ms();
            }
            active_edid_job.reset();
        }
    };

    auto cap = aiyolo::vision::create_v4l2_hdmirx_capture();
    auto last_submit_tp = std::chrono::steady_clock::now();

    while (g_running.load()) {
        reload_pipeline_if_needed();
        process_pending_edid_request();
        if (has_pending_edid_job()) {
            continue;
        }
        capture_reopen_requested.store(false);

        // 首次启动强制真实显示器 EDID 门控：未完成真实显示器 1:1 EDID 采集与回读核验或子进程滞留时，严禁打开 HDMI IN 采集
        bool need_edid_gate = false;
        bool auto_paused = false;
        bool sub_stuck = false;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            if (edid_state.subprocess_stuck) {
                if (aiyolo::vision::check_and_reap_stuck_pgroup(edid_state.stuck_pgid)) {
                    edid_state.subprocess_stuck = false;
                    edid_state.stuck_pgid = 0;
                    if (edid_state.gate_state == "subprocess_stuck_busy") {
                        edid_state.gate_state = "write_failed";
                    }
                }
            }
            sub_stuck = edid_state.subprocess_stuck;
            if (sub_stuck) {
                edid_state.capture_allowed = false;
            } else if (!rcfg.require_first_boot_edid) {
                edid_state.capture_allowed = true;
                edid_state.gate_state = "disabled";
            } else {
                edid_state.capture_allowed = (edid_state.bound_on_disk && edid_state.verified_this_boot);
            }
            need_edid_gate = sub_stuck || (rcfg.require_first_boot_edid && !edid_state.capture_allowed);
            auto_paused = edid_state.auto_rebind_paused;
        }
        if (need_edid_gate) {
            if (sub_stuck || auto_paused) {
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    signal_locked = false;
                    input_timing = sub_stuck
                                       ? "EDID 子进程强杀后尚未确认退出，已锁定采集与写入"
                                       : "已恢复原厂 EDID，等待手动重新绑定真实显示器";
                    edid_state.gate_state = sub_stuck ? "subprocess_stuck_busy" : "restored_waiting_manual_rebind";
                    clear_stale_outputs_locked();
                    cap_fps.reset();
                }
                for (int w = 0; w < 10 && g_running.load() && !capture_reopen_requested.load() && !has_pending_edid_job(); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                continue;
            }

            auto sub = run_edid_helper_ex(edid_script, {"ensure-boot", "--state-dir", edid_dir}, 25);
            std::string op_tag = "ENSURE_BOOT";
            // T01: 仅当 ensure-boot 明确确认磁盘为真正空白首启 (store_state=="blank" 且 gate_state=="waiting_hdmi_out_monitor" 且未暂停) 时，
            // 才允许自动调用 provision-first-boot；损坏状态 (rc=4)、旧版迁移 (rc=14) 或非首绑绑定 (bound_non_first_boot) 严禁自动换绑新屏！
            bool is_confirmed_blank_first_boot = false;
            if (sub.exit_code == 10 && !sub.subprocess_still_alive && !has_pending_edid_job()) {
                aiyolo::vision::JsonValue ebv;
                std::string eberr;
                if (aiyolo::vision::parse_json(sub.stdout_out, ebv, eberr) && ebv.is_object()) {
                    is_confirmed_blank_first_boot =
                        (ebv.get_string("store_state", "") == "blank") &&
                        (ebv.get_string("gate_state", "") == "waiting_hdmi_out_monitor") &&
                        !ebv.get_bool("auto_rebind_paused", false);
                }
            }
            if (is_confirmed_blank_first_boot) {
                op_tag = "EDID_PROVISION";
                sub = run_edid_helper_ex(edid_script, {"provision-first-boot", "--state-dir", edid_dir}, 25);
            }
            bool now_allowed = false;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                aiyolo::vision::EdidRequestSpec bspec;
                bspec.op = op_tag;
                bspec.require_first_boot_edid = rcfg.require_first_boot_edid;
                aiyolo::vision::EdidPrevVerifiedSnapshot no_prev;
                const auto bdec = aiyolo::vision::evaluate_edid_outcome(
                    bspec,
                    sub.exit_code,
                    sub.stdout_out,
                    edid_state,
                    no_prev,
                    sub.subprocess_still_alive,
                    sub.stuck_pgid);
                edid_state = bdec.next_state;
                now_allowed = edid_state.capture_allowed;
                if (now_allowed) {
                    last_error.clear();
                } else {
                    signal_locked = false;
                    if (edid_state.gate_state == "subprocess_stuck_busy") {
                        input_timing = "EDID 子进程强杀后尚未确认退出，已锁定采集与写入";
                    } else if (edid_state.gate_state == "restored_waiting_manual_rebind") {
                        input_timing = "已恢复原厂 EDID，等待手动重新绑定真实显示器";
                    } else if (edid_state.gate_state == "corrupt_binding") {
                        input_timing = "已确认 EDID 绑定文件损坏，已暂停采集等待人工核查";
                    } else if (edid_state.gate_state == "capacity_exceeded") {
                        input_timing = "当前 HDMI IN 驱动无法完整写入或恢复 EDID，已暂停采集";
                    } else if (edid_state.gate_state == "legacy_migration_required") {
                        input_timing = "检测到旧版 EDID 痕迹，请核对后显式重新绑定";
                    } else {
                        input_timing = "首次启动等待插入显示器(HDMI OUT)";
                    }
                    last_error = !edid_state.last_error.empty()
                                     ? edid_state.last_error
                                     : "首次启动必须将真实显示器插入香橙派 HDMI OUT 完成 1:1 EDID 采集与回读校验";
                    clear_stale_outputs_locked();
                    cap_fps.reset();
                }
            }
            if (!now_allowed) {
                for (int w = 0; w < 10 && g_running.load() && !capture_reopen_requested.load() && !has_pending_edid_job(); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                continue;
            }
        }

        // E06: 打开采集前再次复核是否刚收到新的 EDID 请求，防止重开标志被覆盖
        if (has_pending_edid_job()) {
            continue;
        }

        aiyolo::vision::CaptureConfig cap_cfg;
        aiyolo::vision::LoopoutStream display_stream;
        std::uint32_t baseline_buffers = 0;
        std::uint32_t display_buffers = 0;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            cap_cfg.driver_match = rcfg.driver_match;
            const std::uint32_t min_bufs = static_cast<std::uint32_t>(std::max(2, rcfg.worker_threads + 2));
            baseline_buffers = std::max(rcfg.buffer_count, min_bufs);
            cap_cfg.hdmi_loopout = rcfg.hdmi_loopout && loopout.supported();
            if (cap_cfg.hdmi_loopout) {
                display_buffers = display_buffer_budget(rcfg);
                display_stream.use_rga = rcfg.use_rga;
                if (edid_state.verified_this_boot) display_stream.verified_edid_sha256 = edid_state.readback_sha256;
            }
            cap_cfg.buffer_count = std::max(baseline_buffers, display_buffers);
            desired_buffer_count = cap_cfg.buffer_count;
            cap_cfg.use_rga = rcfg.use_rga;
            cap_cfg.request_dmabuf = rcfg.use_dmabuf;
            cap_cfg.copy_cpu_data = !(rcfg.use_rga && rcfg.use_dmabuf);
            applied_capture_sig = make_capture_sig(rcfg);
        }

        std::string open_err;
        bool opened = cap->open(cap_cfg, open_err);
        // Constrained CMA on a 4GB board must not make detection unavailable.
        // Retry the original capture budget only for allocation/stream failures.
        if (!opened && cap_cfg.hdmi_loopout && cap_cfg.buffer_count > baseline_buffers &&
            (open_err.starts_with("VIDIOC_REQBUFS") || open_err.starts_with("mmap failed") ||
             open_err.starts_with("VIDIOC_STREAMON"))) {
            cap_cfg.buffer_count = baseline_buffers;
            cap_cfg.hdmi_loopout = false;
            open_err.clear();
            opened = cap->open(cap_cfg, open_err);
        }
        if (!opened) {
            active_epoch.fetch_add(1);
            {
                std::lock_guard<std::mutex> lk(state_mu);
                signal_locked = false;
                actual_buffer_count = 0;
                input_timing = "未锁定信号";
                clear_stale_outputs_locked();
                cap_fps.reset();
                if (last_error.empty()) {
                    last_error = open_err;
                }
            }
            for (int i = 0; i < 5 && g_running.load() && !has_pending_edid_job(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            continue;
        }

        const auto timings = cap->query_timings();
        const std::uint32_t got_bufs = cap->actual_buffer_count();
        if (display_buffers) {
            display_stream.input = timings;
            display_stream.generation = cap->signal_generation();
            loopout.start_stream(display_stream, cap_cfg.hdmi_loopout && got_bufs >= display_buffers);
        }
        active_epoch.fetch_add(1);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            signal_locked = true;
            actual_buffer_count = got_bufs;
            counters.signal_generation = cap->signal_generation();
            std::ostringstream toss;
            toss << timings.width << "x" << timings.height << " @ " << std::fixed << std::setprecision(2) << timings.fps << " Hz";
            input_timing = toss.str();
            clear_stale_outputs_locked();
        }

        while (g_running.load()) {
            reload_pipeline_if_needed();
            if (capture_reopen_requested.exchange(false) || has_pending_edid_job()) {
                break;  // R12/E06: 采集配置变更或有 EDID 硬件请求，先安全排空租约并关闭 V4L2
            }

            bool lost = false;
            std::string frame_err;
            auto frame = cap->next_frame(250, lost, frame_err);
            if (lost) {
                active_epoch.fetch_add(1);
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    signal_locked = false;
                    counters.signal_generation = cap->signal_generation();
                    input_timing = "HDMI 信号丢失或时序切换，等待自动重连";
                    clear_stale_outputs_locked();
                    cap_fps.reset();
                }
                break;
            }
            if (!frame.has_value()) {
                continue;
            }
            // Full frames reach KMS before any inference throttle, crop, model,
            // viewer or detection check. The output never waits on inference.
            if (display_buffers) loopout.submit(*frame);

            aiyolo::vision::InferenceParams iparams;
            std::uint64_t frame_epoch = 0;
            int fps_limit = 0;
            bool trk_on = true;
            float trk_low = 0.15F;
            bool viewer_active = false;
            int prev_w = 640, prev_h = 360;
            {
                std::lock_guard<std::mutex> lk(state_mu);
                cap_fps.tick();
                counters.captured_frames++;
                counters.driver_dropped_frames = cap->driver_dropped_frames();
                counters.signal_generation = frame->signal_generation;
                pixel_format = pixel_format_str(frame->format);
                const bool testing = car_class >= 0 && now_steady_ms() < car_until;
                if (testing != car_filter) {
                    car_filter = testing;
                    active_epoch.fetch_add(1);
                    clear_stale_outputs_locked();
                }
                frame_epoch = active_epoch.load();
                iparams = rcfg.infer_params;
                if (testing) iparams.enabled_class_ids = {car_class};
                iparams.use_rga = rcfg.use_rga;
                fps_limit = rcfg.target_fps_limit;
                trk_on = rcfg.tracker_enabled;
                trk_low = rcfg.tracker_cfg.low_thresh;
                viewer_active = rcfg.preview_enabled &&
                                (!rcfg.preview_idle_stop || ((now_steady_ms() - last_preview_viewer_ms.load()) <= 3000));
                prev_w = rcfg.preview_width;
                prev_h = rcfg.preview_height;
            }

            // R13: 启用跟踪时分离候选阈值与展示阈值，不提前丢弃 low_conf_threshold..conf_threshold 之间的 ByteTrack 候选框
            if (trk_on) {
                iparams.conf_threshold = std::min(iparams.conf_threshold, trk_low);
            }

            if (fps_limit > 0) {
                const auto min_gap = std::chrono::microseconds(1000000 / fps_limit);
                const auto now = std::chrono::steady_clock::now();
                if (now - last_submit_tp < min_gap) {
                    continue;
                }
                last_submit_tp = now;
            }

            if (detection_enabled.load() && pool_ready.load(std::memory_order_acquire)) {
                pool.submit(std::move(*frame), iparams, frame_epoch);
            } else if (viewer_active) {
                // R03/R11: 即使未加载模型或暂停检测，仍可输出真实原画预览（无框）；预览时间戳统一受 state_mu 保护
                bool do_encode = false;
                {
                    std::lock_guard<std::mutex> lk(state_mu);
                    const auto now = std::chrono::steady_clock::now();
                    const auto min_gap = std::chrono::microseconds(1000000 / std::max(1, rcfg.preview_max_fps));
                    if (now - last_preview_encode_tp >= min_gap) {
                        last_preview_encode_tp = now;
                        do_encode = true;
                    }
                }
                if (do_encode) {
                    const aiyolo::vision::VideoFrame* pvf = &(*frame);
                    aiyolo::vision::VideoFrame mat;
                    if (frame->cpu_pixels().empty() && frame->materialize_cpu && frame->materialize_cpu(mat.data)) {
                        mat.width = frame->width;
                        mat.height = frame->height;
                        mat.bytes_per_line = frame->bytes_per_line;
                        mat.format = frame->format;
                        pvf = &mat;
                    }
                    int out_w = 0, out_h = 0;
                    std::vector<std::uint8_t> rgb;
                    const aiyolo::vision::RoiRect crop_roi =
                        aiyolo::vision::compute_roi_px(pvf->width, pvf->height, iparams.roi);
                    if (aiyolo::vision::render_preview_roi_rgb24(*pvf, crop_roi, prev_w, prev_h, out_w, out_h, rgb)) {
                        std::lock_guard<std::mutex> lk(state_mu);
                        latest_preview.valid = true;
                        latest_preview.frame_id = frame->frame_id;
                        latest_preview.signal_generation = frame->signal_generation;
                        latest_preview.width = out_w;
                        latest_preview.height = out_h;
                        latest_preview.source_width = frame->width;
                        latest_preview.source_height = frame->height;
                        latest_preview.roi_px = crop_roi;
                        latest_preview.boxes.clear();
                        latest_preview.rgb24 = std::move(rgb);
                        preview_fps.tick();
                    }
                }
            }
        }
        // R11: 关闭采集设备与 DMA-BUF 文件描述符前，必须先停止提交、隔离代次、排空在途推理任务与租约，再关设备！
        active_epoch.fetch_add(1);
        loopout.stop_stream();
        pool.flush_inflight();
        cap->close();
        {
            std::lock_guard<std::mutex> lk(state_mu);
            actual_buffer_count = 0;
        }
    }

    pool.stop();
    ipc.stop();
    if (ipc_thread.joinable()) {
        ipc_thread.join();
    }
    return 0;
}
