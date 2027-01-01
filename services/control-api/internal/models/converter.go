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

package models

import (
	"bufio"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

type ConvertRequest struct {
	officialYOLOv8n  bool
	Filename         string
	ModelID          string
	Name             string
	Arch             string
	Precision        string
	Size             int
	ColorOrder       string
	Layout           string
	Classes          string
	End2End          bool
	CalibrationDir   string
	CalibrationLabel string
}

type ConvertJob struct {
	Download          *DownloadProgress `json:"download,omitempty"`
	ConversionSeconds int               `json:"conversion_seconds,omitempty"`
	meter             *downloadMeter
	convertingSince   time.Time
	JobID             string   `json:"job_id"`
	ModelID           string   `json:"model_id"`
	Filename          string   `json:"filename"`
	Arch              string   `json:"arch"`
	Precision         string   `json:"precision"`
	Size              int      `json:"size"`
	Status            string   `json:"status"` // running | succeeded | failed
	Progress          int      `json:"progress"`
	Stage             string   `json:"stage"`
	Message           string   `json:"message"`
	Simulated         bool     `json:"simulated"`
	CreatedAt         string   `json:"created_at"`
	FinishedAt        string   `json:"finished_at,omitempty"`
	Logs              []string `json:"logs"`
}

type Converter struct {
	mu          sync.Mutex
	store       *Store
	pythonBin   string
	scriptPath  string
	running     bool
	jobs        []*ConvertJob
	onLog       func(level, source, msg string)
	autoCalibFn func(dstDir string, maxFrames int) (int, string, error)
	pauseHook   func() (resume func(), paused bool)
}

func (c *Converter) SetAutoCalibProvider(fn func(dstDir string, maxFrames int) (int, string, error)) {
	c.mu.Lock()
	c.autoCalibFn = fn
	c.mu.Unlock()
}

func (c *Converter) SetPauseInferenceHook(fn func() (resume func(), paused bool)) {
	c.mu.Lock()
	c.pauseHook = fn
	c.mu.Unlock()
}

func NewConverter(store *Store, pythonBin, scriptPath string, onLog func(level, source, msg string)) *Converter {
	if pythonBin == "" {
		pythonBin = "python3"
	}
	return &Converter{
		store:      store,
		pythonBin:  pythonBin,
		scriptPath: scriptPath,
		onLog:      onLog,
	}
}

func (c *Converter) ListJobs() (bool, []ConvertJob) {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]ConvertJob, len(c.jobs))
	for i, j := range c.jobs {
		out[i] = j.snapshot(time.Now())
	}
	return c.running, out
}

func randomHex(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

func sanitizeModelID(raw, filename, arch, precision string, size int) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		base := strings.TrimSuffix(filepath.Base(filename), filepath.Ext(filename))
		var b strings.Builder
		for _, r := range base {
			if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '.' || r == '_' || r == '-' {
				b.WriteRune(r)
			} else {
				b.WriteRune('-')
			}
		}
		stem := strings.Trim(b.String(), "-.")
		if stem == "" {
			stem = "model"
		}
		s = fmt.Sprintf("%s-%s-%s-%d", stem, arch, precision, size)
	}
	if len(s) > 56 {
		s = s[:56]
	}
	return s
}

func (c *Converter) Submit(req ConvertRequest, body io.Reader) (*ConvertJob, int, error) {
	baseName := filepath.Base(strings.TrimSpace(req.Filename))
	ext := strings.ToLower(filepath.Ext(baseName))
	if ext != ".rknn" && ext != ".onnx" && ext != ".pt" {
		return nil, http.StatusBadRequest, errors.New("仅支持上传 .rknn / .onnx / .pt 模型文件")
	}

	arch := strings.ToLower(strings.TrimSpace(req.Arch))
	validArchs := map[string]bool{
		"yolov5": true, "yolov6": true, "yolov7": true, "yolov8": true, "yolov9": true,
		"yolov10": true, "yolo11": true, "yolo12": true, "yolo26": true, "yolox": true,
	}
	if !validArchs[arch] {
		return nil, http.StatusBadRequest, fmt.Errorf("不支持的 YOLO 架构: %s", arch)
	}

	precision := strings.ToLower(strings.TrimSpace(req.Precision))
	if precision == "" {
		precision = "int8"
	}
	if precision != "fp16" && precision != "int8" {
		return nil, http.StatusBadRequest, errors.New("precision 仅支持 fp16 或 int8")
	}

	if req.Size == 0 {
		req.Size = 320
	}
	if !validModelDimension(req.Size) {
		return nil, http.StatusBadRequest, errors.New("size 必须为 " + modelDimensionRule)
	}

	colorOrder := strings.ToUpper(strings.TrimSpace(req.ColorOrder))
	if colorOrder == "" {
		colorOrder = "RGB"
	}
	if colorOrder != "RGB" && colorOrder != "BGR" {
		return nil, http.StatusBadRequest, errors.New("color_order 仅支持 RGB 或 BGR")
	}

	layout := strings.TrimSpace(req.Layout)
	if layout == "" {
		layout = "auto"
	}
	classes := strings.TrimSpace(req.Classes)
	// 留空时允许 convert_model.py 自动识别 .pt / .onnx 内置类别表；仅当用户显式填写时覆盖

	modelID := sanitizeModelID(req.ModelID, baseName, arch, precision, req.Size)
	if modelID == officialID {
		return nil, http.StatusBadRequest, errors.New("该 ID 已为官方小车测试模型保留，请使用其他 ID")
	}
	if !IsValidModelID(modelID) {
		return nil, http.StatusBadRequest, errors.New("模型 ID 格式非法（必须以字母/数字开头，仅允许单级目录名且禁止 ..）")
	}

	c.mu.Lock()
	if c.running {
		c.mu.Unlock()
		return nil, http.StatusConflict, errors.New("已有模型转换任务正在运行，请等待当前任务完成后再提交")
	}
	c.running = true
	c.mu.Unlock()

	jobID := "conv-" + randomHex(6)
	uploadDir := filepath.Join(c.store.Dir(), ".uploads", jobID)
	if err := os.MkdirAll(uploadDir, 0o750); err != nil {
		c.releaseRunning()
		return nil, http.StatusInternalServerError, err
	}
	inputPath := filepath.Join(uploadDir, baseName)
	f, err := os.OpenFile(inputPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o640)
	if err != nil {
		_ = os.RemoveAll(uploadDir)
		c.releaseRunning()
		return nil, http.StatusInternalServerError, err
	}
	written, err := io.Copy(f, body)
	closeErr := f.Close()
	if err != nil || closeErr != nil || written == 0 {
		_ = os.RemoveAll(uploadDir)
		c.releaseRunning()
		if written == 0 {
			return nil, http.StatusBadRequest, errors.New("上传文件内容为空")
		}
		if err != nil {
			return nil, http.StatusBadRequest, fmt.Errorf("读取上传文件失败: %w", err)
		}
		return nil, http.StatusInternalServerError, closeErr
	}

	if ext == ".rknn" {
		if info := inspectRKNN(inputPath); info != nil {
			if layout == "auto" {
				req.Size = info.size
			}
			if err := info.validate(layout, classes, req.Size); err != nil {
				os.RemoveAll(uploadDir)
				c.releaseRunning()
				return nil, http.StatusBadRequest, err
			}
			if classes == "" {
				labels, _ := info.labels(baseName)
				classes = strings.Join(labels, ",")
			}
			arch, layout, precision = info.compatibleArch(arch), info.layout, info.precision
			req.End2End = false
			modelID = sanitizeModelID(req.ModelID, baseName, arch, precision, req.Size)
		}
	}
	job := &ConvertJob{
		JobID:     jobID,
		ModelID:   modelID,
		Filename:  baseName,
		Arch:      arch,
		Precision: precision,
		Size:      req.Size,
		Status:    "running",
		Progress:  5,
		Stage:     "queued",
		Message:   fmt.Sprintf("已接收 %s (%.2f MB)，开始转换打包...", baseName, float64(written)/(1024*1024)),
		Simulated: false,
		CreatedAt: time.Now().UTC().Format(time.RFC3339),
		Logs:      []string{fmt.Sprintf("收到上传文件 %s (%d 字节)，架构=%s 精度=%s 尺寸=%d", baseName, written, arch, precision, req.Size)},
	}

	if c.onLog != nil {
		c.onLog("info", "models", fmt.Sprintf("开始异步模型转换任务 %s: %s (%s/%s)", jobID, modelID, arch, precision))
	}

	return c.enqueue(job, uploadDir, inputPath, ConvertRequest{
		Filename:         baseName,
		ModelID:          modelID,
		Name:             strings.TrimSpace(req.Name),
		Arch:             arch,
		Precision:        precision,
		Size:             req.Size,
		ColorOrder:       colorOrder,
		Layout:           layout,
		Classes:          classes,
		End2End:          req.End2End,
		CalibrationDir:   strings.TrimSpace(req.CalibrationDir),
		CalibrationLabel: strings.TrimSpace(req.CalibrationLabel),
	})
}

func (c *Converter) enqueue(job *ConvertJob, uploadDir, inputPath string, req ConvertRequest) (*ConvertJob, int, error) {
	c.mu.Lock()
	c.jobs = append([]*ConvertJob{job}, c.jobs...)
	if len(c.jobs) > 20 {
		c.jobs = c.jobs[:20]
	}
	cp := job.snapshot(time.Now())
	c.mu.Unlock()
	go c.runJob(job, uploadDir, inputPath, req)
	return &cp, http.StatusAccepted, nil
}

func (c *Converter) releaseRunning() {
	c.mu.Lock()
	c.running = false
	c.mu.Unlock()
}

func (c *Converter) appendJobLine(job *ConvertJob, line string) {
	var ev struct {
		Progress  *int   `json:"progress"`
		Stage     string `json:"stage"`
		Message   string `json:"message"`
		Simulated *bool  `json:"simulated"`
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := json.Unmarshal([]byte(line), &ev); err == nil && ev.Message != "" {
		if ev.Progress != nil {
			job.Progress = max(job.Progress, *ev.Progress)
		}
		if ev.Stage != "" {
			job.Stage = ev.Stage
		}
		job.Message = ev.Message
		if ev.Simulated != nil {
			job.Simulated = *ev.Simulated
		}
		job.Logs = append(job.Logs, ev.Message)
	} else {
		job.Logs = append(job.Logs, line)
	}
	if len(job.Logs) > 80 {
		job.Logs = job.Logs[len(job.Logs)-80:]
	}
}

func (c *Converter) runJob(job *ConvertJob, uploadDir, inputPath string, req ConvertRequest) {
	defer c.releaseRunning()
	defer os.RemoveAll(uploadDir)
	if req.officialYOLOv8n {
		req.CalibrationDir = filepath.Join(uploadDir, "coco128")
		if err := c.prepareOfficial(job, inputPath, req.CalibrationDir); err != nil {
			c.failJob(job, err.Error())
			return
		}
	}

	// T03: 转换与直接导入 .rknn 统一写入独立暂存候选目录，严禁直接覆盖正式模型目录中的已确认权重与清单！
	stagedDir := filepath.Join(uploadDir, "staged")
	if err := os.MkdirAll(stagedDir, 0o750); err != nil {
		c.failJob(job, fmt.Sprintf("创建候选暂存目录失败: %v", err))
		return
	}

	ext := strings.ToLower(filepath.Ext(inputPath))
	if req.Precision == "int8" && (ext == ".onnx" || ext == ".pt") && req.CalibrationDir == "" {
		c.mu.Lock()
		fn := c.autoCalibFn
		c.mu.Unlock()
		if fn != nil {
			autoDir := filepath.Join(uploadDir, "auto_calib")
			if err := os.MkdirAll(autoDir, 0o750); err != nil {
				c.failJob(job, fmt.Sprintf("创建自动校准目录失败: %v", err))
				return
			}
			c.appendJobLine(job, `{"progress":12,"stage":"auto_calib","message":"未上传手动校准包，正在准备 HDMI IN 真实画面用于 INT8 量化校准..."}`)
			n, srcDesc, aerr := fn(autoDir, 12)
			if aerr != nil || n == 0 {
				msg := "当前为 INT8 量化模式，但未上传校准包且无法获取 HDMI IN 校准帧；请先启动视觉采集接入 HDMI IN、上传场景校准图 .zip，或切换为 FP16 模式"
				if aerr != nil {
					msg += ": " + aerr.Error()
				}
				c.failJob(job, msg)
				return
			}
			req.CalibrationDir = autoDir
			if req.CalibrationLabel == "" {
				req.CalibrationLabel = fmt.Sprintf("auto_hdmi_%df", n)
			}
			if srcDesc == "" {
				srcDesc = fmt.Sprintf("已自动采集 %d 帧 HDMI IN 实时画面作为 INT8 校准集", n)
			}
			c.appendJobLine(job, fmt.Sprintf(`{"progress":18,"stage":"auto_calib_done","message":%q}`, srcDesc))
		}
	}

	// .onnx / .pt 板端编译会占用较多 CPU 与内存：自动暂停实时 NPU 推理释放资源，转换结束（无论成败）自动恢复
	if ext == ".onnx" || ext == ".pt" {
		c.mu.Lock()
		pHook := c.pauseHook
		c.mu.Unlock()
		if pHook != nil {
			if resumeFn, paused := pHook(); paused && resumeFn != nil {
				c.appendJobLine(job, `{"progress":20,"stage":"pause_infer","message":"已自动暂停实时 NPU 推理，释放 CPU/内存专注模型转换（完成后自动恢复）..."}`)
				defer func() {
					resumeFn()
					c.appendJobLine(job, "模型转换流程结束，已自动恢复实时 NPU 推理")
				}()
			}
		}
	}

	args := []string{
		c.scriptPath,
		"--input", inputPath,
		"--output-dir", stagedDir,
		"--id", req.ModelID,
		"--name", req.Name,
		"--arch", req.Arch,
		"--precision", req.Precision,
		"--size", strconv.Itoa(req.Size),
		"--color-order", req.ColorOrder,
		"--classes", req.Classes,
		"--layout", req.Layout,
		"--candidate-only",
	}
	if strings.TrimSpace(req.Classes) != "" {
		args = append(args, "--classes-explicit")
	}
	if req.End2End {
		args = append(args, "--end2end")
	}
	if req.CalibrationDir != "" {
		args = append(args, "--calibration-dir", req.CalibrationDir)
	}
	if req.CalibrationLabel != "" {
		args = append(args, "--calibration-label", req.CalibrationLabel)
	}

	cmd := exec.Command(c.pythonBin, args...)
	cmd.Env = append(os.Environ(), "PYTHONUTF8=1", "PYTHONIOENCODING=utf-8")
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		c.failJob(job, fmt.Sprintf("创建标准输出管道失败: %v", err))
		return
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		c.failJob(job, fmt.Sprintf("启动转换脚本失败: %v", err))
		return
	}

	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 0, 16*1024), 256*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line != "" {
			c.appendJobLine(job, line)
		}
	}

	if err := cmd.Wait(); err != nil {
		c.mu.Lock()
		msg := job.Message
		if job.Stage != "error" {
			msg = ""
		}
		c.mu.Unlock()
		if msg == "" {
			msg = fmt.Sprintf("转换进程异常退出: %v", err)
		}
		c.failJob(job, msg)
		return
	}

	if _, err := c.store.RegisterCandidateFromDir(req.ModelID, stagedDir); err != nil {
		c.failJob(job, fmt.Sprintf("模型候选注册失败: %v", err))
		return
	}

	c.mu.Lock()
	job.Status = "succeeded"
	job.Progress = 100
	job.Stage = "done"
	job.FinishedAt = time.Now().UTC().Format(time.RFC3339)
	c.mu.Unlock()
	if c.onLog != nil {
		c.onLog("info", "models", fmt.Sprintf("模型转换任务 %s 已完成并注册: %s", job.JobID, job.ModelID))
	}
}

// InspectFile 读取上传的模型文件元数据（.pt 内置 names / .onnx 元数据与输出维度 / 输入边长），供前端自动展示与客户自选。
func (c *Converter) InspectFile(filename, arch string, body io.Reader) (map[string]any, int, error) {
	baseName := filepath.Base(strings.TrimSpace(filename))
	ext := strings.ToLower(filepath.Ext(baseName))
	if ext != ".rknn" && ext != ".onnx" && ext != ".pt" {
		return nil, http.StatusBadRequest, errors.New("仅支持探测 .rknn / .onnx / .pt 模型文件")
	}
	if arch == "" {
		arch = "yolov8"
	}
	tmpDir, err := os.MkdirTemp("", "aiyolo-inspect-*")
	if err != nil {
		return nil, http.StatusInternalServerError, err
	}
	defer os.RemoveAll(tmpDir)

	tmpFile := filepath.Join(tmpDir, baseName)
	f, err := os.OpenFile(tmpFile, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return nil, http.StatusInternalServerError, err
	}
	n, cpErr := io.Copy(f, body)
	closeErr := f.Close()
	if cpErr != nil || closeErr != nil || n == 0 {
		return nil, http.StatusBadRequest, errors.New("读取模型文件失败或文件为空")
	}

	if ext == ".rknn" {
		if info := inspectRKNN(tmpFile); info != nil {
			return info.preview(baseName, arch), http.StatusOK, nil
		}
	}
	cmd := exec.Command(c.pythonBin, c.scriptPath, "--inspect-only", "--input", tmpFile, "--arch", arch)
	cmd.Env = append(os.Environ(), "PYTHONUTF8=1", "PYTHONIOENCODING=utf-8")
	out, runErr := cmd.CombinedOutput()
	if runErr != nil {
		return nil, http.StatusInternalServerError, fmt.Errorf("模型类别探测失败: %s", strings.TrimSpace(string(out)))
	}
	// 取最后一行有效 JSON
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if strings.HasPrefix(line, "{") {
			var parsed map[string]any
			if json.Unmarshal([]byte(line), &parsed) == nil {
				return parsed, http.StatusOK, nil
			}
		}
	}
	return nil, http.StatusInternalServerError, errors.New("模型探测未返回有效 JSON")
}

func (c *Converter) failJob(job *ConvertJob, msg string) {
	c.mu.Lock()
	if job.meter != nil {
		job.Download = job.meter.progress(time.Now())
		job.Download.BytesPerSecond = 0
		job.meter = nil
	}
	job.Status = "failed"
	job.Stage = "error"
	job.Message = msg
	job.FinishedAt = time.Now().UTC().Format(time.RFC3339)
	c.mu.Unlock()
	if c.onLog != nil {
		c.onLog("warn", "models", fmt.Sprintf("模型转换任务 %s 失败: %s", job.JobID, msg))
	}
}
