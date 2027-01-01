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

package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

type RoiConfig struct {
	Mode        string  `json:"mode"`
	X           float64 `json:"x"`
	Y           float64 `json:"y"`
	Width       float64 `json:"width"`
	Height      float64 `json:"height"`
	PixelWidth  int     `json:"pixel_width,omitempty"`
	PixelHeight int     `json:"pixel_height,omitempty"`
}

type NetworkConfig struct {
	Interface          string   `json:"interface"`
	Hostname           string   `json:"hostname"`
	Mode               string   `json:"mode"`
	StaticIP           string   `json:"static_ip,omitempty"`
	FallbackWiredIP    string   `json:"fallback_wired_ip,omitempty"`
	NetmaskPrefix      int      `json:"netmask_prefix,omitempty"`
	Gateway            string   `json:"gateway,omitempty"`
	DNS                []string `json:"dns,omitempty"`
	BindControlPort    int      `json:"bind_control_port"`
	RollbackTimeoutSec int      `json:"rollback_timeout_sec"`
}

type Preset struct {
	Name                string    `json:"name"`
	ConfidenceThreshold float64   `json:"confidence_threshold"`
	NmsIouThreshold     float64   `json:"nms_iou_threshold"`
	Roi                 RoiConfig `json:"roi"`
	EnabledClassIDs     []int     `json:"enabled_class_ids"`
}

type MtkmboxTrigger struct {
	ID      string `json:"id"`
	Name    string `json:"name"`
	Enabled bool   `json:"enabled"`
	Button  string `json:"button"`
	Edge    string `json:"edge"`
	Action  string `json:"action"`
	Target  string `json:"target,omitempty"`
}

type MtkmboxConfig struct {
	Autostart      bool             `json:"autostart"`
	Enabled        bool             `json:"enabled"`
	Protocol       string           `json:"protocol"`
	PortPath       string           `json:"port_path"`
	BaudRate       int              `json:"baud_rate"`
	PollIntervalMs int              `json:"poll_interval_ms"`
	DebounceMs     int              `json:"debounce_ms"`
	Triggers       []MtkmboxTrigger `json:"triggers"`
}

type OtaConfig struct {
	ManifestURL    string `json:"manifest_url"`
	Channel        string `json:"channel"`
	AutoCheck      bool   `json:"auto_check"`
	AllowDowngrade bool   `json:"allow_downgrade"`
}

type FeedbackConfig struct {
	EndpointURL               string `json:"endpoint_url"`
	IncludeDiagnosticsDefault bool   `json:"include_diagnostics_default"`
	IncludeLogsDefault        bool   `json:"include_logs_default"`
}

type TrackerConfig struct {
	Enabled            bool    `json:"enabled"`
	HighConfThreshold  float64 `json:"high_conf_threshold"`
	LowConfThreshold   float64 `json:"low_conf_threshold"`
	AppearanceWeight   float64 `json:"appearance_weight"`
	GmcEnabled         bool    `json:"gmc_enabled"`
	MaxCoastFrames     int     `json:"max_coast_frames"`
	CoastVelocityDecay float64 `json:"coast_velocity_decay"`
	ReacquireIouMin    float64 `json:"reacquire_iou_min"`
}

// A missing switch defaults to off. Reject explicit null, which encoding/json
// silently accepts for a plain bool even when the receiving value is true.
type LoopoutEnabled bool

func (enabled *LoopoutEnabled) UnmarshalJSON(data []byte) error {
	switch string(data) {
	case "true":
		*enabled = true
	case "false":
		*enabled = false
	default:
		return errors.New("vision.hdmi_loopout must be a boolean")
	}
	return nil
}

type Config struct {
	SchemaVersion string `json:"schema_version"`
	ConfigVersion int    `json:"config_version"`
	UpdatedAt     string `json:"updated_at"`
	Vision        struct {
		Autostart             bool           `json:"autostart"`
		HDMILoopout           LoopoutEnabled `json:"hdmi_loopout"`
		DeviceDiscovery       string         `json:"device_discovery"`
		DriverMatch           string         `json:"driver_match"`
		PixelFormatPreference []string       `json:"pixel_format_preference"`
		UseRGA                bool           `json:"use_rga"`
		UseDmabuf             bool           `json:"use_dmabuf"`
		BufferCount           int            `json:"buffer_count"`
		InferenceMode         string         `json:"inference_mode,omitempty"`
		WorkerThreads         int            `json:"worker_threads,omitempty"`
		NpuCoreMask           string         `json:"npu_core_mask,omitempty"`
		OutOfOrderPolicy      string         `json:"out_of_order_policy,omitempty"`
		NativeInt8Postprocess *bool          `json:"native_int8_postprocess,omitempty"`
		TargetFpsLimit        int            `json:"target_fps_limit"`
	} `json:"vision"`
	Tracker *TrackerConfig `json:"tracker,omitempty"`
	Detection struct {
		Enabled                   bool      `json:"enabled"`
		ActiveModelID             string    `json:"active_model_id"`
		ActiveModelSHA256         string    `json:"active_model_sha256,omitempty"`
		ActiveModelManifestSHA256 string    `json:"active_model_manifest_sha256,omitempty"`
		ConfidenceThreshold       float64   `json:"confidence_threshold"`
		NmsIouThreshold     float64   `json:"nms_iou_threshold"`
		MaxDetections       int       `json:"max_detections"`
		Roi                 RoiConfig `json:"roi"`
		EnabledClassIDs     []int     `json:"enabled_class_ids"`
		ActivePreset        string    `json:"active_preset"`
		Presets             []Preset  `json:"presets"`
	} `json:"detection"`
	Preview struct {
		Enabled               bool   `json:"enabled"`
		Protocol              string `json:"protocol"`
		Width                 int    `json:"width"`
		Height                int    `json:"height"`
		MaxFPS                int    `json:"max_fps"`
		JpegQuality           int    `json:"jpeg_quality"`
		IdleStopWhenNoViewer  bool   `json:"idle_stop_when_no_viewer"`
	} `json:"preview"`
	Mtkmbox MtkmboxConfig `json:"mtkmbox"`
	MouseBridge *struct {
		Autostart          bool   `json:"autostart"`
		Enabled            bool   `json:"enabled"`
		Mode               string `json:"mode"`
		AllowBasicFallback bool   `json:"allow_basic_fallback"`
		UdcName            string `json:"udc_name"`
		ReportQueueCap     int    `json:"report_queue_capacity"`
	} `json:"mouse_bridge,omitempty"`
	Network NetworkConfig `json:"network"`
	System struct {
		Theme                string `json:"theme"`
		LogLevel             string `json:"log_level"`
		RecordVideo          bool   `json:"record_video"`
		UploadCloud          bool   `json:"upload_cloud"`
		EdidWriteEnabled     bool   `json:"edid_write_enabled"`
		RequireFirstBootEdid *bool  `json:"require_first_boot_edid,omitempty"`
	} `json:"system"`
	Ota      *OtaConfig      `json:"ota,omitempty"`
	Feedback *FeedbackConfig `json:"feedback,omitempty"`
}

func isHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
			return false
		}
	}
	return true
}

// RequireFirstBootEnabled 返回配置是否强制要求首次真实显示器 1:1 EDID 绑定（默认 true）。
func RequireFirstBootEnabled(c Config) bool {
	if c.System.RequireFirstBootEdid == nil {
		return true
	}
	return *c.System.RequireFirstBootEdid
}

// CheckProtectedFields 统一保护普通保存、配置导入与回滚场景下的生效模型与首次绑定强约束（T07/F03/F06/R05/E03）。
func CheckProtectedFields(cur, next Config) (int, error) {
	if next.Detection.ActiveModelID != cur.Detection.ActiveModelID ||
		next.Detection.ActiveModelSHA256 != cur.Detection.ActiveModelSHA256 ||
		next.Detection.ActiveModelManifestSHA256 != cur.Detection.ActiveModelManifestSHA256 {
		return 400, errors.New("禁止通过普通配置保存/导入更改生效模型（active_model_id / active_model_sha256 / active_model_manifest_sha256），请使用 POST /api/v1/models/switch 完成完整校验与视觉端试跑")
	}
	if RequireFirstBootEnabled(cur) && !RequireFirstBootEnabled(next) {
		return 403, errors.New("出厂强制首次真实显示器 1:1 EDID 约束不可通过普通配置保存、导入或回滚关闭")
	}
	return 0, nil
}

// NormalizeNpuCoreMask 将前后端和历史配置里的 NPU 核心掩码统一规范为小写枚举（R12）。
func NormalizeNpuCoreMask(mask string) (string, bool) {
	switch mask {
	case "":
		return "", true
	case "core0", "CORE_0":
		return "core0", true
	case "core1", "CORE_1":
		return "core1", true
	case "core2", "CORE_2":
		return "core2", true
	case "core0_1", "CORE_0_1", "core01":
		return "core0_1", true
	case "core0_1_2", "CORE_0_1_2", "core012":
		return "core0_1_2", true
	case "auto", "AUTO":
		return "auto", true
	default:
		return "", false
	}
}

func validateRoi(r RoiConfig) error {
	switch r.Mode {
	case "full", "rect":
		if r.Width <= 0 || r.Height <= 0 || r.X < 0 || r.Y < 0 {
			return errors.New("invalid roi bounds")
		}
		if r.X+r.Width > 1.0001 || r.Y+r.Height > 1.0001 {
			return errors.New("roi exceeds normalized frame bounds")
		}
		return nil
	case "center_px":
		if r.PixelWidth < 32 || r.PixelWidth > 3840 || r.PixelHeight < 32 || r.PixelHeight > 2160 {
			return errors.New("roi.pixel_width/pixel_height out of range ([32,3840] x [32,2160])")
		}
		return nil
	default:
		return errors.New("roi.mode must be full, rect, or center_px")
	}
}

func Validate(c *Config) error {
	if c.SchemaVersion != "1.0" {
		return errors.New("schema_version must be 1.0")
	}
	if c.Vision.BufferCount < 2 || c.Vision.BufferCount > 8 {
		return errors.New("vision.buffer_count out of range [2, 8]")
	}
	if c.Vision.InferenceMode != "" && c.Vision.InferenceMode != "single_core" && c.Vision.InferenceMode != "multi_core" {
		return errors.New("vision.inference_mode must be single_core or multi_core")
	}
	if c.Vision.WorkerThreads != 0 && (c.Vision.WorkerThreads < 1 || c.Vision.WorkerThreads > 3) {
		return errors.New("vision.worker_threads out of range [1, 3]")
	}
	if normMask, ok := NormalizeNpuCoreMask(c.Vision.NpuCoreMask); !ok {
		return errors.New("vision.npu_core_mask invalid")
	} else {
		c.Vision.NpuCoreMask = normMask
	}
	if c.Vision.OutOfOrderPolicy != "" && c.Vision.OutOfOrderPolicy != "drop_stale" && c.Vision.OutOfOrderPolicy != "reorder_strict" {
		return errors.New("vision.out_of_order_policy must be drop_stale or reorder_strict")
	}
	if c.Vision.TargetFpsLimit < 0 || c.Vision.TargetFpsLimit > 240 {
		return errors.New("vision.target_fps_limit out of range [0, 240]")
	}
	if c.Tracker != nil {
		if c.Tracker.HighConfThreshold < 0.10 || c.Tracker.HighConfThreshold > 0.95 {
			return errors.New("tracker.high_conf_threshold out of range [0.10, 0.95]")
		}
		if c.Tracker.LowConfThreshold < 0.05 || c.Tracker.LowConfThreshold > 0.60 {
			return errors.New("tracker.low_conf_threshold out of range [0.05, 0.60]")
		}
		if c.Tracker.LowConfThreshold >= c.Tracker.HighConfThreshold {
			return errors.New("tracker.low_conf_threshold must be less than high_conf_threshold")
		}
		if c.Tracker.AppearanceWeight < 0.0 || c.Tracker.AppearanceWeight > 0.85 {
			return errors.New("tracker.appearance_weight out of range [0.0, 0.85]")
		}
		if c.Tracker.MaxCoastFrames < 1 || c.Tracker.MaxCoastFrames > 60 {
			return errors.New("tracker.max_coast_frames out of range [1, 60]")
		}
		if c.Tracker.CoastVelocityDecay < 0.80 || c.Tracker.CoastVelocityDecay > 1.0 {
			return errors.New("tracker.coast_velocity_decay out of range [0.80, 1.0]")
		}
		if c.Tracker.ReacquireIouMin < 0.05 || c.Tracker.ReacquireIouMin > 0.80 {
			return errors.New("tracker.reacquire_iou_min out of range [0.05, 0.80]")
		}
	}
	if c.Detection.ActiveModelSHA256 != "" && !isHex64(c.Detection.ActiveModelSHA256) {
		return errors.New("detection.active_model_sha256 must be 64-char hex when set")
	}
	if c.Detection.ActiveModelManifestSHA256 != "" && !isHex64(c.Detection.ActiveModelManifestSHA256) {
		return errors.New("detection.active_model_manifest_sha256 must be 64-char hex when set")
	}
	if c.Detection.ConfidenceThreshold < 0.05 || c.Detection.ConfidenceThreshold > 0.99 {
		return errors.New("confidence_threshold out of range [0.05, 0.99]")
	}
	if c.Detection.NmsIouThreshold < 0.05 || c.Detection.NmsIouThreshold > 0.95 {
		return errors.New("nms_iou_threshold out of range [0.05, 0.95]")
	}
	if c.Detection.MaxDetections < 1 || c.Detection.MaxDetections > 300 {
		return errors.New("max_detections out of range [1, 300]")
	}
	if err := validateRoi(c.Detection.Roi); err != nil {
		return err
	}
	for _, p := range c.Detection.Presets {
		if err := validateRoi(p.Roi); err != nil {
			return fmt.Errorf("preset %s: %w", p.Name, err)
		}
	}
	if c.Preview.MaxFPS < 1 || c.Preview.MaxFPS > 120 {
		return errors.New("preview.max_fps out of range [1, 120]")
	}
	if c.Preview.JpegQuality != 0 && (c.Preview.JpegQuality < 30 || c.Preview.JpegQuality > 95) {
		return errors.New("preview.jpeg_quality out of range [30, 95]")
	}
	if c.Preview.Width != 0 && (c.Preview.Width < 320 || c.Preview.Width > 1920) {
		return errors.New("preview.width out of range [320, 1920]")
	}
	if c.Preview.Height != 0 && (c.Preview.Height < 180 || c.Preview.Height > 1080) {
		return errors.New("preview.height out of range [180, 1080]")
	}
	if c.System.LogLevel != "" && c.System.LogLevel != "debug" && c.System.LogLevel != "info" && c.System.LogLevel != "warn" && c.System.LogLevel != "error" {
		return errors.New("system.log_level must be debug/info/warn/error")
	}
	if c.System.RecordVideo || c.System.UploadCloud {
		return errors.New("record_video and upload_cloud must remain false")
	}
	if c.Mtkmbox.Protocol != "" && c.Mtkmbox.Protocol != "auto" && c.Mtkmbox.Protocol != "makcu_ascii" && c.Mtkmbox.Protocol != "ferrum_ascii" {
		return errors.New("invalid mtkmbox.protocol")
	}
	switch c.Mtkmbox.BaudRate {
	case 0:
		c.Mtkmbox.BaudRate = 4000000
	case 115200, 921600, 1000000, 2000000, 3000000, 4000000:
	default:
		return errors.New("不支持的串口波特率")
	}
	if c.Mtkmbox.PollIntervalMs != 0 && (c.Mtkmbox.PollIntervalMs < 1 || c.Mtkmbox.PollIntervalMs > 500) {
		return errors.New("mtkmbox.poll_interval_ms out of range [1, 500]")
	}
	supportedActions := map[string]bool{
		"toggle_detection": true,
		"start_detection":  true,
		"stop_detection":   true,
		"log_event":        true,
	}
	legacyDisabledActions := map[string]bool{
		"toggle_preview": true,
		"switch_preset":  true,
		"local_webhook":  true,
	}
	for _, tr := range c.Mtkmbox.Triggers {
		if tr.Action == "circle_test" {
			switch tr.Button {
			case "left", "right", "middle", "side1", "side2":
			default:
				return errors.New("转圈测试需要有效的物理按键")
			}
			if tr.Edge != "while_held" || tr.Target != "" || (tr.Enabled && c.Mtkmbox.Protocol == "ferrum_ascii") {
				return errors.New("转圈测试仅支持 MAKCU 按住触发，不接受额外参数")
			}
			continue
		}
		if supportedActions[tr.Action] {
			continue
		}
		if !tr.Enabled && legacyDisabledActions[tr.Action] {
			continue
		}
		return fmt.Errorf("unsupported trigger action on board: %s", tr.Action)
	}
	return nil
}

func cloneNetwork(n NetworkConfig) NetworkConfig {
	out := n
	if n.DNS != nil {
		out.DNS = append([]string(nil), n.DNS...)
	}
	return out
}

// Store 负责原子保存配置、保留上一版本，并独立持久化最近一次已确认的网络配置（R09）。
type Store struct {
	mu               sync.Mutex
	path             string
	bakPath          string
	netSnapPath      string
	current          Config
	confirmedNetwork NetworkConfig
}

func NewStore(path string) (*Store, error) {
	s := &Store{
		path:        path,
		bakPath:     path + ".prev",
		netSnapPath: filepath.Join(filepath.Dir(path), "confirmed_network.json"),
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read config: %w", err)
	}
	if err := json.Unmarshal(data, &s.current); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if err := Validate(&s.current); err != nil {
		return nil, fmt.Errorf("invalid config: %w", err)
	}
	if rawNet, err := os.ReadFile(s.netSnapPath); err == nil {
		var savedNet NetworkConfig
		if jerr := json.Unmarshal(rawNet, &savedNet); jerr == nil && savedNet.Interface != "" {
			s.confirmedNetwork = cloneNetwork(savedNet)
		} else {
			s.confirmedNetwork = cloneNetwork(s.current.Network)
		}
	} else {
		s.confirmedNetwork = cloneNetwork(s.current.Network)
		if b, merr := json.MarshalIndent(s.confirmedNetwork, "", "  "); merr == nil {
			_ = writeFileAtomic(s.netSnapPath, b)
		}
	}
	return s, nil
}

func (s *Store) ConfirmedNetwork() NetworkConfig {
	s.mu.Lock()
	defer s.mu.Unlock()
	return cloneNetwork(s.confirmedNetwork)
}

func (s *Store) NetSnapPath() string {
	return s.netSnapPath
}

// SaveConfirmedNetworkSnapshot 将指定已实际下发的网络快照持久化为独立网络回滚基线（R09）。
func (s *Store) SaveConfirmedNetworkSnapshot(target NetworkConfig) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	snap := cloneNetwork(target)
	raw, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(s.netSnapPath), 0o750); err != nil {
		return err
	}
	if err := writeFileAtomic(s.netSnapPath, raw); err != nil {
		return err
	}
	s.confirmedNetwork = snap
	return nil
}

// SaveConfirmedNetwork 仅在管理员明确确认网络可达后提交当前网络段为已确认基线（R09）。
func (s *Store) SaveConfirmedNetwork() error {
	return s.SaveConfirmedNetworkSnapshot(s.Get().Network)
}

// RollbackNetworkOnly 仅回滚 network 段至最近一次已确认基线，保留期间对检测/跟踪/模型等其他配置的修改（R09）。
func (s *Store) RollbackNetworkOnly() (Config, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	targetNet := cloneNetwork(s.confirmedNetwork)
	if rawNet, err := os.ReadFile(s.netSnapPath); err == nil {
		var diskNet NetworkConfig
		if jerr := json.Unmarshal(rawNet, &diskNet); jerr == nil && diskNet.Interface != "" {
			targetNet = cloneNetwork(diskNet)
		}
	}
	next := s.current
	next.Network = targetNet
	if err := Validate(&next); err != nil {
		return s.current, err
	}
	next.ConfigVersion = s.current.ConfigVersion + 1
	next.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	raw, err := json.MarshalIndent(next, "", "  ")
	if err != nil {
		return s.current, err
	}
	if err := writeFileAtomic(s.path, raw); err != nil {
		return s.current, err
	}
	s.current = next
	return s.current, nil
}

func (s *Store) Get() Config {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.current
}

func (s *Store) UpdateAtomic(next Config) (Config, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.updateLocked(next)
}

var ErrStaleLoopout = errors.New("HDMI 环出设置已在其他页面更改，请刷新后再保存")

// UpdateFromClient guards only explicit switches in full configuration PUTs.
// Legacy imports omit the field and continue to default to off.
func (s *Store) UpdateFromClient(next Config, hasLoopout bool) (Config, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if hasLoopout && next.ConfigVersion < s.current.ConfigVersion && next.Vision.HDMILoopout != s.current.Vision.HDMILoopout {
		return s.current, ErrStaleLoopout
	}
	return s.updateLocked(next)
}

// UpdateHDMILoopout reads the latest configuration under the same lock used
// for persistence so toggling the display cannot overwrite other settings.
func (s *Store) UpdateHDMILoopout(enabled bool) (Config, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := s.current
	next.Vision.HDMILoopout = LoopoutEnabled(enabled)
	return s.updateLocked(next)
}

// UpdateActiveModel commits the verified model fields against the latest
// configuration. A concurrent display switch must survive a slow model trial.
func (s *Store) UpdateActiveModel(id, sha, manifestSHA string) (Config, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := s.current
	next.Detection.ActiveModelID = id
	next.Detection.ActiveModelSHA256 = sha
	next.Detection.ActiveModelManifestSHA256 = manifestSHA
	return s.updateLocked(next)
}

func (s *Store) updateLocked(next Config) (Config, error) {
	if err := Validate(&next); err != nil {
		return s.current, err
	}
	next.ConfigVersion = s.current.ConfigVersion + 1
	next.UpdatedAt = time.Now().UTC().Format(time.RFC3339)

	if err := os.MkdirAll(filepath.Dir(s.path), 0o750); err != nil {
		return s.current, err
	}
	// 先备份上一有效版本
	if oldBytes, err := json.MarshalIndent(s.current, "", "  "); err == nil {
		_ = writeFileAtomic(s.bakPath, oldBytes)
	}
	raw, err := json.MarshalIndent(next, "", "  ")
	if err != nil {
		return s.current, err
	}
	if err := writeFileAtomic(s.path, raw); err != nil {
		return s.current, err
	}
	s.current = next
	return s.current, nil
}

func (s *Store) Rollback() (Config, error) {
	return s.RollbackChecked(nil)
}

func (s *Store) RollbackChecked(check func(Config) error) (Config, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	data, err := os.ReadFile(s.bakPath)
	if err != nil {
		return s.current, errors.New("no previous backup config available")
	}
	var prev Config
	if err := json.Unmarshal(data, &prev); err != nil {
		return s.current, err
	}
	// T07/F06: 通用配置回滚必须保护已确认生效模型（ID、权重摘要与清单摘要）及强制首绑约束，不可借回滚关闭首绑或清空生效模型
	prev.Detection.ActiveModelID = s.current.Detection.ActiveModelID
	prev.Detection.ActiveModelSHA256 = s.current.Detection.ActiveModelSHA256
	prev.Detection.ActiveModelManifestSHA256 = s.current.Detection.ActiveModelManifestSHA256
	if RequireFirstBootEnabled(s.current) {
		enforced := true
		prev.System.RequireFirstBootEdid = &enforced
	}
	if err := Validate(&prev); err != nil {
		return s.current, err
	}
	if check != nil {
		if err := check(prev); err != nil {
			return s.current, err
		}
	}
	prev.ConfigVersion = s.current.ConfigVersion + 1
	prev.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	raw, err := json.MarshalIndent(prev, "", "  ")
	if err != nil {
		return s.current, err
	}
	if err := writeFileAtomic(s.path, raw); err != nil {
		return s.current, err
	}
	s.current = prev
	return s.current, nil
}

func writeFileAtomic(target string, data []byte) error {
	tmp := target + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o640)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, target)
}
