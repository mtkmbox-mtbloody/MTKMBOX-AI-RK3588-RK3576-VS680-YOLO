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
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
)

type InputSpec struct {
	Width      int    `json:"width"`
	Height     int    `json:"height"`
	Channels   int    `json:"channels"`
	ColorOrder string `json:"color_order"`
	Dtype      string `json:"dtype"`
	Normalize  struct {
		Mean []float64 `json:"mean"`
		Std  []float64 `json:"std"`
	} `json:"normalize"`
}

type QuantSpec struct {
	Mode               string `json:"mode"`
	CalibrationDataset string `json:"calibration_dataset"`
}

type Manifest struct {
	SchemaVersion      string    `json:"schema_version"`
	ID                 string    `json:"id"`
	Name               string    `json:"name"`
	Version            string    `json:"version,omitempty"`
	Arch               string    `json:"arch"`
	ModelFile          string    `json:"model_file"`
	SHA256             string    `json:"sha256"`
	ManifestSHA256     string    `json:"manifest_sha256,omitempty"`
	TargetPlatform     string    `json:"target_platform"`
	RknnToolkitVersion string    `json:"rknn_toolkit_version,omitempty"`
	Input              InputSpec `json:"input"`
	Quantization       QuantSpec `json:"quantization"`
	OutputLayout       string      `json:"output_layout"`
	DecoderVersion     string      `json:"decoder_version"`
	Anchors            [][]float64 `json:"anchors,omitempty"`
	Classes            []string    `json:"classes"`
	Notes              string      `json:"notes,omitempty"`
	Valid              bool        `json:"valid"`
	HasWeights         bool        `json:"has_weights"`
	TrialStatus        string      `json:"trial_status,omitempty"`
}

var (
	reID                       = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`)
	reSHA                      = regexp.MustCompile(`^[a-fA-F0-9]{64}$`)
	ErrCandidateVersionChanged = errors.New("候选模型版本已变化，请刷新模型列表后重新确认")
	ErrInvalidModelVersionSpec = errors.New("模型版本约束参数不完整或格式非法（sha256 与 manifest_sha256 必须同时提供合法 64 位十六进制或同时省略）")
)

func IsValidModelID(id string) bool {
	if !reID.MatchString(id) {
		return false
	}
	if id == "." || id == ".." || id == ".uploads" || id == "index.json" {
		return false
	}
	if strings.Contains(id, "..") || strings.Contains(id, "/") || strings.Contains(id, "\\") {
		return false
	}
	return true
}

// resolveModelDir 严格确保目标路径是模型根目录下的普通直接子目录，拦截符号链接与目录穿越（R07）。
func (s *Store) resolveModelDir(id string) (string, error) {
	if !IsValidModelID(id) {
		return "", errors.New("非法模型 ID（仅允许以字母/数字开头的单级目录名，禁止特殊目录名与 ..）")
	}
	absRoot, err := filepath.Abs(s.dir)
	if err != nil {
		return "", err
	}
	target := filepath.Clean(filepath.Join(absRoot, id))
	if target == absRoot || filepath.Dir(target) != absRoot {
		return "", errors.New("模型目录越界（必须位于模型根目录直接子目录下）")
	}
	if fi, err := os.Lstat(target); err == nil {
		if fi.Mode()&os.ModeSymlink != 0 {
			return "", errors.New("拒绝操作符号链接模型目录")
		}
	}
	return target, nil
}

func writeFileAtomic(dst string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o750); err != nil {
		return err
	}
	tmp := dst + ".tmp"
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
	// 若目标已存在且为目录（例如故障注入），Rename 会返回明确错误且及时清理临时文件
	if err := os.Rename(tmp, dst); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

func computeRegularFileSHA256(path string) (string, error) {
	fi, err := os.Lstat(path)
	if err != nil || fi.IsDir() || fi.Mode()&os.ModeSymlink != 0 || fi.Size() == 0 {
		return "", errors.New("模型包缺少有效 .rknn 权重文件")
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	_, copyErr := io.Copy(h, f)
	_ = f.Close()
	if copyErr != nil {
		return "", copyErr
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func versionedWeightsFilename(origName, shaHex string) string {
	filename := filepath.Base(origName)
	baseStem := strings.TrimSuffix(filename, ".rknn")
	if baseStem == "" {
		baseStem = "model"
	}
	lowSHA := strings.ToLower(shaHex)
	if len(lowSHA) < 12 {
		return filename
	}
	verSuffix := "_" + lowSHA[:12]
	if strings.HasSuffix(strings.ToLower(baseStem), verSuffix) {
		return filename
	}
	return baseStem + verSuffix + ".rknn"
}

func hasConfirmedManifest(targetDir string) bool {
	st, err := os.Lstat(filepath.Join(targetDir, "confirmed_manifest.json"))
	return err == nil && !st.IsDir() && st.Mode()&os.ModeSymlink == 0
}

// CanonicalManifestSHA256 计算与 C++ model_loader.hpp 逐字节一致的推理清单规范摘要（F06）：
// 同时锁定 ID、权重 SHA256、平台、架构、输入尺寸/通道/色序/类型、输出布局、解码器、类别表与锚框。
func CanonicalManifestSHA256(m Manifest) string {
	plat := m.TargetPlatform
	if plat == "" {
		plat = "rk3588"
	}
	arch := m.Arch
	if arch == "" {
		arch = "yolov8"
	}
	inW := m.Input.Width
	if inW == 0 {
		inW = 640
	}
	inH := m.Input.Height
	if inH == 0 {
		inH = 640
	}
	inC := m.Input.Channels
	if inC == 0 {
		inC = 3
	}
	colorOrder := m.Input.ColorOrder
	if colorOrder == "" {
		colorOrder = "RGB"
	}
	dtype := m.Input.Dtype
	if dtype == "" {
		dtype = "uint8"
	}
	layout := m.OutputLayout
	if layout == "" {
		layout = "yolov8_dfl_3branch"
	}
	decoder := m.DecoderVersion
	if decoder == "" {
		decoder = "yolov8_dfl_v1"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "id=%s\n", m.ID)
	fmt.Fprintf(&b, "sha256=%s\n", strings.ToLower(m.SHA256))
	fmt.Fprintf(&b, "target_platform=%s\n", plat)
	fmt.Fprintf(&b, "arch=%s\n", arch)
	fmt.Fprintf(&b, "input=%dx%dx%d:%s:%s\n", inW, inH, inC, colorOrder, dtype)
	fmt.Fprintf(&b, "output_layout=%s\n", layout)
	fmt.Fprintf(&b, "decoder_version=%s\n", decoder)
	b.WriteString("classes=")
	for i, c := range m.Classes {
		if i > 0 {
			b.WriteByte('\x1f')
		}
		b.WriteString(c)
	}
	b.WriteString("\nanchors=")
	for gi, grp := range m.Anchors {
		if gi > 0 {
			b.WriteByte(';')
		}
		for vi, v := range grp {
			if vi > 0 {
				b.WriteByte(',')
			}
			fmt.Fprintf(&b, "%d", int64(math.Round(v*1000.0)))
		}
	}
	b.WriteByte('\n')
	sum := sha256.Sum256([]byte(b.String()))
	return hex.EncodeToString(sum[:])
}

func readValidatedManifestFile(path string) (Manifest, error) {
	st, err := os.Lstat(path)
	if err != nil || st.IsDir() || st.Mode()&os.ModeSymlink != 0 {
		return Manifest{}, fmt.Errorf("缺少有效清单文件 %s", filepath.Base(path))
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return Manifest{}, fmt.Errorf("读取 %s 失败: %w", filepath.Base(path), err)
	}
	var m Manifest
	if err := json.Unmarshal(raw, &m); err != nil {
		return Manifest{}, fmt.Errorf("解析 %s 失败: %w", filepath.Base(path), err)
	}
	if errs := ValidateManifest(&m); len(errs) > 0 {
		return Manifest{}, errors.New("清单校验失败: " + strings.Join(errs, "; "))
	}
	m.ManifestSHA256 = CanonicalManifestSHA256(m)
	return m, nil
}

// writeCandidateManifestFiles 将候选写入不可变 candidates/<manifest_sha256>/manifest.json 与 candidate_manifest.json（T03/F05/F06）：
// 1. 只要已存在 confirmed_manifest.json，绝不覆写正式 manifest.json。
// 2. F05 旧格式保护：即便尚无 confirmed_manifest.json，若目录内已存在其他版本（或异常）的 manifest.json，
//    上传新候选也绝不覆盖现有启动文件 manifest.json！仅在全新空目录或同版本更新文件名时写入。
func (s *Store) writeCandidateManifestFiles(targetDir string, m Manifest) error {
	if err := os.MkdirAll(targetDir, 0o750); err != nil {
		return err
	}
	msha := CanonicalManifestSHA256(m)
	m.ManifestSHA256 = msha
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	candVerDir := filepath.Join(targetDir, "candidates", msha)
	if err := os.MkdirAll(candVerDir, 0o750); err != nil {
		return err
	}
	if err := writeFileAtomic(filepath.Join(candVerDir, "manifest.json"), raw); err != nil {
		return err
	}
	if err := writeFileAtomic(filepath.Join(targetDir, "candidate_manifest.json"), raw); err != nil {
		return err
	}
	if !hasConfirmedManifest(targetDir) {
		manPath := filepath.Join(targetDir, "manifest.json")
		allowWriteMain := false
		if _, stErr := os.Lstat(manPath); os.IsNotExist(stErr) {
			allowWriteMain = true
		} else if existing, rErr := readValidatedManifestFile(manPath); rErr == nil && existing.ManifestSHA256 == msha {
			allowWriteMain = true
		}
		if allowWriteMain {
			if err := writeFileAtomic(manPath, raw); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *Store) writeModelManifestFile(m Manifest) error {
	targetDir, err := s.resolveModelDir(m.ID)
	if err != nil {
		return err
	}
	return s.writeCandidateManifestFiles(targetDir, m)
}

// VerifyCompletePackage 严格核对索引、对应不可变磁盘清单（按完整 manifest_sha256 定位）、实际权重文件及三方一致（R05/T03/T08/F06）。
func (s *Store) VerifyCompletePackage(id string) (Manifest, string, error) {
	m, ok := s.Find(id)
	if !ok || !m.Valid {
		return Manifest{}, "", errors.New("模型未登记或清单未通过校验")
	}
	if !m.HasWeights {
		return Manifest{}, "", errors.New("模型尚未上传权重文件 (.rknn)，禁止切换为生效模型")
	}
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return Manifest{}, "", err
	}

	wantMSHA := CanonicalManifestSHA256(m)
	var mPath string
	// F06: 仅当已确认版本的完整 manifest_sha256（含类别/色序/解码参数，而非仅权重摘要）与当前候选完全一致时，才核对正式 manifest.json
	if hasConfirmedManifest(targetDir) {
		if cm, cerr := readValidatedManifestFile(filepath.Join(targetDir, "confirmed_manifest.json")); cerr == nil && cm.ManifestSHA256 == wantMSHA {
			mPath = filepath.Join(targetDir, "manifest.json")
		}
	}
	if mPath == "" {
		candVer := filepath.Join(targetDir, "candidates", wantMSHA, "manifest.json")
		if _, err := os.Lstat(candVer); err == nil {
			mPath = candVer
		}
	}
	if mPath == "" {
		revVer := filepath.Join(targetDir, "revisions", wantMSHA, "manifest.json")
		if _, err := os.Lstat(revVer); err == nil {
			mPath = revVer
		}
	}
	if mPath == "" {
		candLatest := filepath.Join(targetDir, "candidate_manifest.json")
		if _, err := os.Lstat(candLatest); err == nil {
			mPath = candLatest
		} else {
			mPath = filepath.Join(targetDir, "manifest.json")
		}
	}

	diskM, err := readValidatedManifestFile(mPath)
	if err != nil {
		return Manifest{}, "", fmt.Errorf("模型包磁盘清单校验失败: %w", err)
	}
	if diskM.ID != m.ID {
		return Manifest{}, "", fmt.Errorf("磁盘清单的 id (%s) 与索引 (%s) 不一致", diskM.ID, m.ID)
	}
	if !strings.EqualFold(diskM.SHA256, m.SHA256) {
		return Manifest{}, "", fmt.Errorf("磁盘清单的 sha256 (%s) 与索引 (%s) 不一致", diskM.SHA256, m.SHA256)
	}
	if diskM.ManifestSHA256 != wantMSHA {
		return Manifest{}, "", fmt.Errorf("磁盘清单的规范元数据摘要 (%s) 与索引 (%s) 不一致（类别/色序/解码参数可能冲突）", diskM.ManifestSHA256[:12], wantMSHA[:12])
	}
	if filepath.Base(diskM.ModelFile) != filepath.Base(m.ModelFile) {
		return Manifest{}, "", fmt.Errorf("磁盘清单的 model_file (%s) 与索引 (%s) 不一致", diskM.ModelFile, m.ModelFile)
	}
	wPath := filepath.Join(targetDir, filepath.Base(diskM.ModelFile))
	gotSHA, err := computeRegularFileSHA256(wPath)
	if err != nil {
		return Manifest{}, "", err
	}
	if !strings.EqualFold(gotSHA, diskM.SHA256) {
		return Manifest{}, "", fmt.Errorf("模型权重磁盘 SHA256 校验失败: expected %s got %s", diskM.SHA256, gotSHA)
	}
	diskM.SHA256 = gotSHA
	diskM.ManifestSHA256 = CanonicalManifestSHA256(diskM)
	diskM.Valid = true
	diskM.HasWeights = true
	return diskM, gotSHA, nil
}

// VerifyPackageByVersion 在完整包校验基础上强制核对前端选定的 3 元组版本 (id, sha256, manifest_sha256)（G01）。
// 兼容策略：当 sha256 与 manifest_sha256 同时为空时沿用旧版按 ID 切换；只要提供了任一版本摘要，
// 两者必须均为合法 64 位十六进制且与当前磁盘候选完全一致，若候选已被并发覆盖为 C 则返回 ErrCandidateVersionChanged (409)。
func (s *Store) VerifyPackageByVersion(id, wantSHA, wantMSHA string) (Manifest, string, error) {
	cleanSHA := strings.ToLower(strings.TrimSpace(wantSHA))
	cleanMSHA := strings.ToLower(strings.TrimSpace(wantMSHA))
	if cleanSHA == "" && cleanMSHA == "" {
		return s.VerifyCompletePackage(id)
	}
	if cleanSHA == "" || cleanMSHA == "" || !reSHA.MatchString(cleanSHA) || !reSHA.MatchString(cleanMSHA) {
		return Manifest{}, "", ErrInvalidModelVersionSpec
	}
	cur, ok := s.Find(id)
	if !ok || !cur.Valid {
		return Manifest{}, "", errors.New("模型未登记或清单未通过校验")
	}
	curMSHA := CanonicalManifestSHA256(cur)
	if !strings.EqualFold(cur.SHA256, cleanSHA) || !strings.EqualFold(curMSHA, cleanMSHA) {
		curSHAShort := cur.SHA256
		if len(curSHAShort) > 12 {
			curSHAShort = curSHAShort[:12]
		}
		return Manifest{}, "", fmt.Errorf("%w: 请求版本 (%s/%s) 与当前候选 (%s/%s) 不一致",
			ErrCandidateVersionChanged, cleanSHA[:12], cleanMSHA[:12], curSHAShort, curMSHA[:12])
	}
	candM, gotSHA, err := s.VerifyCompletePackage(id)
	if err != nil {
		return Manifest{}, "", err
	}
	if !strings.EqualFold(gotSHA, cleanSHA) || !strings.EqualFold(candM.ManifestSHA256, cleanMSHA) {
		return Manifest{}, "", fmt.Errorf("%w: 核验期间候选模型已变更为 (%s/%s)",
			ErrCandidateVersionChanged, gotSHA[:12], candM.ManifestSHA256[:12])
	}
	return candM, gotSHA, nil
}

// VerifyConfirmedRevision 按完整版本 (expectedSHA, expectedMSHA) 精确核验已确认版本（F05/F06）：
// 即使提交中断导致 confirmed_manifest.json 与 config.json 暂不同步，仍可从不可变 revisions/<msha> 精确恢复最后一次完整提交！
func (s *Store) VerifyConfirmedRevision(id, expectedSHA, expectedMSHA string) (Manifest, string, error) {
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return Manifest{}, "", err
	}
	var mPath string
	cleanMSHA := strings.ToLower(strings.TrimSpace(expectedMSHA))
	if cleanMSHA != "" {
		revPath := filepath.Join(targetDir, "revisions", cleanMSHA, "manifest.json")
		if _, err := os.Lstat(revPath); err == nil {
			mPath = revPath
		}
	}
	if mPath == "" {
		mPath = filepath.Join(targetDir, "confirmed_manifest.json")
	}
	cm, err := readValidatedManifestFile(mPath)
	if err != nil {
		return Manifest{}, "", err
	}
	if cm.ID != id {
		return Manifest{}, "", fmt.Errorf("已确认清单的 id (%s) 与请求 (%s) 不一致", cm.ID, id)
	}
	if expectedSHA != "" && !strings.EqualFold(cm.SHA256, expectedSHA) {
		return Manifest{}, "", fmt.Errorf("已确认清单权重摘要 (%s) 与期望 (%s) 不一致", cm.SHA256, expectedSHA)
	}
	if cleanMSHA != "" && cm.ManifestSHA256 != cleanMSHA {
		return Manifest{}, "", fmt.Errorf("已确认清单元数据摘要 (%s) 与期望 (%s) 不一致", cm.ManifestSHA256, cleanMSHA)
	}
	wPath := filepath.Join(targetDir, filepath.Base(cm.ModelFile))
	gotSHA, err := computeRegularFileSHA256(wPath)
	if err != nil {
		return Manifest{}, "", fmt.Errorf("已确认模型权重校验失败: %w", err)
	}
	if !strings.EqualFold(gotSHA, cm.SHA256) {
		return Manifest{}, "", fmt.Errorf("已确认模型权重 SHA256 不匹配: expected %s got %s", cm.SHA256, gotSHA)
	}
	cm.SHA256 = gotSHA
	cm.ManifestSHA256 = CanonicalManifestSHA256(cm)
	cm.Valid = true
	cm.HasWeights = true
	return cm, gotSHA, nil
}

// VerifyConfirmedActive 严格核对已确认生效版本 confirmed_manifest.json 与磁盘实际权重 SHA256（T03/T08）。
func (s *Store) VerifyConfirmedActive(id string) (Manifest, string, error) {
	return s.VerifyConfirmedRevision(id, "", "")
}

// MigrateLegacyActiveModel 验证并固定旧格式配置（仅有 active_model_id，缺少摘要与 confirmed_manifest.json）（F05）。
// 仅在磁盘原有 manifest.json 与对应 .rknn 权重完整通过校验时才写入不可变 revisions/<msha> 与 confirmed_manifest.json，绝不误认未确认候选。
func (s *Store) MigrateLegacyActiveModel(id string) (Manifest, string, string, error) {
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return Manifest{}, "", "", err
	}
	if hasConfirmedManifest(targetDir) {
		cm, sha, err := s.VerifyConfirmedActive(id)
		if err != nil {
			return Manifest{}, "", "", err
		}
		// 确保不可变 revisions/<msha> 存在
		if err := s.StageConfirmedRevision(cm); err != nil {
			return Manifest{}, "", "", err
		}
		return cm, sha, cm.ManifestSHA256, nil
	}
	legacyPath := filepath.Join(targetDir, "manifest.json")
	m, err := readValidatedManifestFile(legacyPath)
	if err != nil {
		return Manifest{}, "", "", fmt.Errorf("旧版模型 %s 迁移核验失败（缺少或损坏 manifest.json）: %w", id, err)
	}
	if m.ID != id {
		return Manifest{}, "", "", fmt.Errorf("旧版 manifest.json id (%s) 与配置 (%s) 不一致", m.ID, id)
	}
	wPath := filepath.Join(targetDir, filepath.Base(m.ModelFile))
	gotSHA, err := computeRegularFileSHA256(wPath)
	if err != nil {
		return Manifest{}, "", "", fmt.Errorf("旧版模型 %s 权重核验失败: %w", id, err)
	}
	if !strings.EqualFold(gotSHA, m.SHA256) {
		return Manifest{}, "", "", fmt.Errorf("旧版模型 %s 权重 SHA256 不一致: expected %s got %s", id, m.SHA256, gotSHA)
	}
	m.SHA256 = gotSHA
	m.ManifestSHA256 = CanonicalManifestSHA256(m)
	m.Valid = true
	m.HasWeights = true
	if err := s.CommitConfirmedManifest(m); err != nil {
		return Manifest{}, "", "", err
	}
	return m, gotSHA, m.ManifestSHA256, nil
}

// StageConfirmedRevision 将不可变版本清单原子写入 revisions/<manifest_sha256>/manifest.json（F05/F06）。
func (s *Store) StageConfirmedRevision(m Manifest) error {
	targetDir, err := s.resolveModelDir(m.ID)
	if err != nil {
		return err
	}
	m.ManifestSHA256 = CanonicalManifestSHA256(m)
	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	revDir := filepath.Join(targetDir, "revisions", m.ManifestSHA256)
	if err := os.MkdirAll(revDir, 0o750); err != nil {
		return err
	}
	return writeFileAtomic(filepath.Join(revDir, "manifest.json"), raw)
}

// RemoveUnconfirmedActiveFiles 在首次激活（无旧版模型）配置提交失败时清理 confirmed_manifest.json，确保磁盘回到未激活空闲态（F04）。
func (s *Store) RemoveUnconfirmedActiveFiles(id string) error {
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return err
	}
	confPath := filepath.Join(targetDir, "confirmed_manifest.json")
	st, err := os.Lstat(confPath)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if st.IsDir() {
		return errors.New("confirmed_manifest.json 为异常目录，拒绝删除")
	}
	return os.Remove(confPath)
}

// CommitConfirmedManifest 使用本次试跑固定的具体清单快照原子提交不可变 revisions/<msha>、confirmed_manifest.json 与 manifest.json（T08/F05/F06）。
// 严禁重新按 ID 查询索引，防止同名并发上传把未试跑的新候选写入确认快照。
func (s *Store) CommitConfirmedManifest(m Manifest) error {
	if errs := ValidateManifest(&m); len(errs) > 0 {
		return errors.New("待确认清单校验失败: " + strings.Join(errs, "; "))
	}
	targetDir, err := s.resolveModelDir(m.ID)
	if err != nil {
		return err
	}
	wPath := filepath.Join(targetDir, filepath.Base(m.ModelFile))
	gotSHA, err := computeRegularFileSHA256(wPath)
	if err != nil {
		return fmt.Errorf("确认前校验权重文件失败: %w", err)
	}
	if !strings.EqualFold(gotSHA, m.SHA256) {
		return fmt.Errorf("确认前权重文件 SHA256 不匹配: expected %s got %s", m.SHA256, gotSHA)
	}
	m.SHA256 = gotSHA
	m.ManifestSHA256 = CanonicalManifestSHA256(m)
	m.Valid = true
	m.HasWeights = true
	m.TrialStatus = "已通过视觉端张量校验与试跑并确认生效"

	raw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	// F05/F06: 先落盘不可变 revisions/<msha>/manifest.json（绝不覆盖旧版 revisions/<old_msha>），再更新确认与兼容视图
	revDir := filepath.Join(targetDir, "revisions", m.ManifestSHA256)
	if err := os.MkdirAll(revDir, 0o750); err != nil {
		return fmt.Errorf("创建不可变版本目录失败: %w", err)
	}
	if err := writeFileAtomic(filepath.Join(revDir, "manifest.json"), raw); err != nil {
		return fmt.Errorf("写入不可变 revisions 清单失败: %w", err)
	}
	if err := writeFileAtomic(filepath.Join(targetDir, "confirmed_manifest.json"), raw); err != nil {
		return fmt.Errorf("写入 confirmed_manifest.json 失败: %w", err)
	}
	if err := writeFileAtomic(filepath.Join(targetDir, "manifest.json"), raw); err != nil {
		return fmt.Errorf("写入正式 manifest.json 失败: %w", err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	// 仅在索引中同 ID 仍为本次提交的同一完整版本（含 manifest_sha256）或尚无条目时更新索引，避免覆盖期间新上传的未试跑候选
	found := false
	for i := range s.items {
		if s.items[i].ID == m.ID {
			found = true
			if CanonicalManifestSHA256(s.items[i]) == m.ManifestSHA256 {
				s.items[i] = m
			}
			break
		}
	}
	if !found {
		s.items = append(s.items, m)
	}
	return s.persistLocked()
}

// MarkConfirmedActive 兼容入口：按当前索引查找并经由 CommitConfirmedManifest 提交（保留既有单测兼容）。
func (s *Store) MarkConfirmedActive(id string) error {
	m, ok := s.Find(id)
	if !ok {
		return errors.New("model not found")
	}
	return s.CommitConfirmedManifest(m)
}

// RestoreConfirmedActive 在试跑或配置提交失败时，先真实核验旧权重内容 SHA256 与清单，再恢复正式与索引状态（T03/T08）。
func (s *Store) RestoreConfirmedActive(id string) (Manifest, bool, error) {
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return Manifest{}, false, err
	}
	cPath := filepath.Join(targetDir, "confirmed_manifest.json")
	if _, err := os.Lstat(cPath); err != nil {
		if os.IsNotExist(err) {
			return Manifest{}, false, nil
		}
		return Manifest{}, false, err
	}
	prev, gotSHA, err := s.VerifyConfirmedActive(id)
	if err != nil {
		return Manifest{}, false, err
	}
	prev.SHA256 = gotSHA
	prev.Valid = true
	prev.HasWeights = true
	raw, err := json.MarshalIndent(prev, "", "  ")
	if err != nil {
		return Manifest{}, false, err
	}
	if err := writeFileAtomic(filepath.Join(targetDir, "manifest.json"), raw); err != nil {
		return Manifest{}, false, err
	}
	if err := writeFileAtomic(filepath.Join(targetDir, "candidate_manifest.json"), raw); err != nil {
		return Manifest{}, false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	replaced := false
	for i := range s.items {
		if s.items[i].ID == prev.ID {
			s.items[i] = prev
			replaced = true
			break
		}
	}
	if !replaced {
		s.items = append(s.items, prev)
	}
	if err := s.persistLocked(); err != nil {
		return Manifest{}, false, err
	}
	return prev, true, nil
}

const modelDimensionRule = "160..1280 且为 32 的倍数"

func validModelDimension(n int) bool {
	return n >= 160 && n <= 1280 && n%32 == 0
}

func ValidateManifest(m *Manifest) []string {
	var errs []string
	if m.SchemaVersion != "1.0" {
		errs = append(errs, "schema_version 必须为 1.0")
	}
	if !IsValidModelID(m.ID) {
		errs = append(errs, "id 格式非法（必须以字母/数字开头，仅允许单级目录名且禁止 ..）")
	}
	if strings.TrimSpace(m.Name) == "" {
		errs = append(errs, "name 不能为空")
	}
	if m.TargetPlatform != "rk3588" {
		errs = append(errs, "target_platform 仅支持 rk3588")
	}
	if !strings.HasSuffix(m.ModelFile, ".rknn") {
		errs = append(errs, "model_file 必须以 .rknn 结尾")
	}
	if !reSHA.MatchString(m.SHA256) {
		errs = append(errs, "sha256 必须为 64 位十六进制")
	}
	if !validModelDimension(m.Input.Width) {
		errs = append(errs, "input.width 必须为 "+modelDimensionRule)
	}
	if !validModelDimension(m.Input.Height) {
		errs = append(errs, "input.height 必须为 "+modelDimensionRule)
	}
	if m.Input.Channels != 3 {
		errs = append(errs, "input.channels 必须为 3")
	}
	if m.Input.ColorOrder != "RGB" && m.Input.ColorOrder != "BGR" {
		errs = append(errs, "input.color_order 必须为 RGB 或 BGR")
	}
	validArchs := map[string]bool{
		"yolov5": true, "yolov6": true, "yolov7": true, "yolov8": true, "yolov9": true,
		"yolov10": true, "yolo11": true, "yolo12": true, "yolo26": true, "yolox": true,
	}
	if !validArchs[m.Arch] {
		errs = append(errs, "不支持的 YOLO 架构: "+m.Arch)
	}
	validLayouts := map[string]bool{
		"yolov5_xywh_obj_cls_flat":       true,
		"yolov5_anchor_3branch":          true,
		"yolov8_dfl_3branch":             true,
		"yolov8_dfl_3branch_score_sum":   true,
		"yolov8_xywh_cls_flat":           true,
		"yolo26_direct_3branch":          true,
		"yolo26_direct_3branch_score_sum": true,
		"yolo26_end2end_xyxy":            true,
	}
	if !validLayouts[m.OutputLayout] {
		errs = append(errs, "不支持的 output_layout: "+m.OutputLayout)
	}
	if (m.OutputLayout == "yolov5_xywh_obj_cls_flat" || m.OutputLayout == "yolov5_anchor_3branch") && m.DecoderVersion != "yolov5_v1" {
		errs = append(errs, m.OutputLayout+" 需要 decoder_version=yolov5_v1")
	}
	if (m.OutputLayout == "yolov8_dfl_3branch" || m.OutputLayout == "yolov8_dfl_3branch_score_sum") && m.DecoderVersion != "yolov8_dfl_v1" {
		errs = append(errs, m.OutputLayout+" 需要 decoder_version=yolov8_dfl_v1")
	}
	if m.OutputLayout == "yolov8_xywh_cls_flat" && m.DecoderVersion != "yolov8_v1" {
		errs = append(errs, "yolov8_xywh_cls_flat 需要 decoder_version=yolov8_v1")
	}
	if (m.OutputLayout == "yolo26_direct_3branch" || m.OutputLayout == "yolo26_direct_3branch_score_sum") && m.DecoderVersion != "yolo26_direct_v1" {
		errs = append(errs, m.OutputLayout+" 需要 decoder_version=yolo26_direct_v1")
	}
	if m.OutputLayout == "yolo26_end2end_xyxy" && m.DecoderVersion != "yolo26_end2end_v1" {
		errs = append(errs, "yolo26_end2end_xyxy 需要 decoder_version=yolo26_end2end_v1")
	}
	if len(m.Classes) == 0 {
		errs = append(errs, "classes 不能为空")
	}
	if len(m.Anchors) > 0 {
		if len(m.Anchors) != 3 {
			errs = append(errs, "anchors 若提供则必须包含 3 组尺度锚框")
		} else {
			for i, grp := range m.Anchors {
				if len(grp) < 2 || len(grp)%2 != 0 {
					errs = append(errs, fmt.Sprintf("anchors[%d] 必须为偶数个正数", i))
				}
				for _, v := range grp {
					if v <= 0 {
						errs = append(errs, fmt.Sprintf("anchors[%d] 包含非正数值", i))
						break
					}
				}
			}
		}
	}
	return errs
}

type Store struct {
	mu      sync.Mutex
	dir     string
	idxPath string
	items   []Manifest
}

func NewStore(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return nil, err
	}
	s := &Store{
		dir:     dir,
		idxPath: filepath.Join(dir, "index.json"),
	}
	if raw, err := os.ReadFile(s.idxPath); err == nil {
		_ = json.Unmarshal(raw, &s.items)
	}
	return s, nil
}

func (s *Store) Dir() string {
	return s.dir
}

// RegisterCandidateFromDir 从隔离转换暂存目录接收新候选，仅写入内容版本权重与候选清单，绝不覆写已确认旧版本（T03）。
func (s *Store) RegisterCandidateFromDir(id, stagedRoot string) (Manifest, error) {
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return Manifest{}, err
	}
	stagedModelDir := filepath.Join(stagedRoot, id)
	candPath := filepath.Join(stagedModelDir, "candidate_manifest.json")
	if _, err := os.Lstat(candPath); err != nil {
		candPath = filepath.Join(stagedModelDir, "manifest.json")
	}
	m, err := readValidatedManifestFile(candPath)
	if err != nil {
		return Manifest{}, err
	}
	if m.ID != id {
		return Manifest{}, fmt.Errorf("暂存清单 id (%s) 与目标模型 id (%s) 不一致", m.ID, id)
	}
	stagedWeights := filepath.Join(stagedModelDir, filepath.Base(m.ModelFile))
	gotSHA, err := computeRegularFileSHA256(stagedWeights)
	if err != nil {
		return Manifest{}, err
	}
	if !strings.EqualFold(gotSHA, m.SHA256) {
		return Manifest{}, fmt.Errorf("暂存权重 SHA256 不匹配: expected %s got %s", m.SHA256, gotSHA)
	}
	if err := os.MkdirAll(targetDir, 0o750); err != nil {
		return Manifest{}, err
	}
	versionedName := versionedWeightsFilename(m.ModelFile, gotSHA)
	dstWeights := filepath.Join(targetDir, versionedName)
	tmpWeights := dstWeights + ".tmp"
	srcF, err := os.Open(stagedWeights)
	if err != nil {
		return Manifest{}, err
	}
	dstF, err := os.OpenFile(tmpWeights, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o640)
	if err != nil {
		_ = srcF.Close()
		return Manifest{}, err
	}
	_, cpErr := io.Copy(dstF, srcF)
	_ = srcF.Close()
	syncErr := dstF.Sync()
	closeErr := dstF.Close()
	if cpErr != nil || syncErr != nil || closeErr != nil {
		_ = os.Remove(tmpWeights)
		if cpErr != nil {
			return Manifest{}, cpErr
		}
		if syncErr != nil {
			return Manifest{}, syncErr
		}
		return Manifest{}, closeErr
	}
	if err := os.Rename(tmpWeights, dstWeights); err != nil {
		_ = os.Remove(tmpWeights)
		return Manifest{}, err
	}
	m.ModelFile = versionedName
	m.SHA256 = gotSHA
	m.ManifestSHA256 = CanonicalManifestSHA256(m)
	m.Valid = true
	m.HasWeights = true
	m.TrialStatus = "已完成转换/校验（位于候选区，待 NPU 试跑切换）"

	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.writeCandidateManifestFiles(targetDir, m); err != nil {
		return Manifest{}, err
	}
	replaced := false
	for i := range s.items {
		if s.items[i].ID == m.ID {
			s.items[i] = m
			replaced = true
			break
		}
	}
	if !replaced {
		s.items = append(s.items, m)
	}
	if err := s.persistLocked(); err != nil {
		return Manifest{}, err
	}
	return m, nil
}

func (s *Store) RegisterFromDisk(id string) (Manifest, error) {
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return Manifest{}, err
	}
	mPath := filepath.Join(targetDir, "candidate_manifest.json")
	if _, err := os.Lstat(mPath); err != nil {
		mPath = filepath.Join(targetDir, "manifest.json")
	}
	m, err := readValidatedManifestFile(mPath)
	if err != nil {
		return Manifest{}, err
	}
	if m.ID != id {
		return Manifest{}, fmt.Errorf("磁盘清单 id (%s) 与请求 id (%s) 不一致", m.ID, id)
	}
	rknnPath := filepath.Join(targetDir, filepath.Base(m.ModelFile))
	gotSHA, err := computeRegularFileSHA256(rknnPath)
	if err != nil {
		return Manifest{}, errors.New("converted .rknn weights file missing")
	}
	if !strings.EqualFold(gotSHA, m.SHA256) {
		return Manifest{}, fmt.Errorf("converted .rknn weights SHA256 mismatch: expected %s got %s", m.SHA256, gotSHA)
	}
	m.SHA256 = gotSHA
	m.ManifestSHA256 = CanonicalManifestSHA256(m)
	s.mu.Lock()
	defer s.mu.Unlock()
	m.Valid = true
	m.HasWeights = true
	m.TrialStatus = "已完成转换/校验（通过 SHA256，待 NPU 试跑）"
	if err := s.writeCandidateManifestFiles(targetDir, m); err != nil {
		return Manifest{}, err
	}
	replaced := false
	for i := range s.items {
		if s.items[i].ID == m.ID {
			s.items[i] = m
			replaced = true
			break
		}
	}
	if !replaced {
		s.items = append(s.items, m)
	}
	if err := s.persistLocked(); err != nil {
		return Manifest{}, err
	}
	return m, nil
}

func (s *Store) List() []Manifest {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Manifest, len(s.items))
	copy(out, s.items)
	for i := range out {
		out[i].ManifestSHA256 = CanonicalManifestSHA256(out[i])
	}
	return out
}

func (s *Store) Find(id string) (Manifest, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range s.items {
		if m.ID == id {
			return m, true
		}
	}
	return Manifest{}, false
}

func (s *Store) RegisterManifest(m Manifest) (Manifest, []string) {
	if m.ID == officialID {
		return m, []string{"该 ID 已为官方小车测试模型保留，请使用其他 ID"}
	}
	errs := ValidateManifest(&m)
	if len(errs) > 0 {
		return m, errs
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	m.SHA256 = strings.ToLower(m.SHA256)
	m.ManifestSHA256 = CanonicalManifestSHA256(m)
	m.Valid = true
	if m.TrialStatus == "" {
		m.TrialStatus = "清单校验通过（待上传权重并上板试跑）"
	}
	targetDir, dirErr := s.resolveModelDir(m.ID)
	if dirErr != nil {
		return m, []string{dirErr.Error()}
	}
	replaced := false
	for i := range s.items {
		if s.items[i].ID == m.ID {
			// R05/F06: 同 ID 且相同权重摘要时，先实盘核验旧版本权重文件完整再允许复用；否则要求重新上传权重
			if strings.EqualFold(s.items[i].SHA256, m.SHA256) && s.items[i].HasWeights {
				candFile := filepath.Base(s.items[i].ModelFile)
				if diskSHA, err := computeRegularFileSHA256(filepath.Join(targetDir, candFile)); err == nil && strings.EqualFold(diskSHA, m.SHA256) {
					m.HasWeights = true
					m.ModelFile = candFile
				} else {
					m.HasWeights = false
				}
			} else {
				m.HasWeights = false
			}
			s.items[i] = m
			replaced = true
			break
		}
	}
	if !replaced {
		s.items = append(s.items, m)
	}
	if err := s.writeModelManifestFile(m); err != nil {
		return m, []string{"写入模型目录 manifest.json 失败: " + err.Error()}
	}
	_ = s.persistLocked()
	return m, nil
}

// SaveWeightsStream 流式写入 .rknn 文件并严格校验 SHA256，校验失败时立即删除临时文件。
func (s *Store) SaveWeightsStream(id string, r io.Reader) (string, error) {
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	idx := -1
	for i := range s.items {
		if s.items[i].ID == id {
			idx = i
			break
		}
	}
	if idx < 0 {
		s.mu.Unlock()
		return "", errors.New("model manifest not found")
	}
	wantSHA := strings.ToLower(s.items[idx].SHA256)
	wantMSHA := CanonicalManifestSHA256(s.items[idx])
	filename := filepath.Base(s.items[idx].ModelFile)
	s.mu.Unlock()

	if err := os.MkdirAll(targetDir, 0o750); err != nil {
		return "", err
	}
	// R05/T03: 按内容摘要生成不可变版本文件名（<stem>_<sha12>.rknn），绝不原地覆盖仍在运行的同 ID 旧版权重文件，确保试跑失败可真实回退！
	versionedName := versionedWeightsFilename(filename, wantSHA)
	tmpPath := filepath.Join(targetDir, versionedName+".tmp")
	finalPath := filepath.Join(targetDir, versionedName)

	f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o640)
	if err != nil {
		return "", err
	}
	h := sha256.New()
	if _, err := io.Copy(io.MultiWriter(f, h), r); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return "", err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return "", err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return "", err
	}
	gotSHA := hex.EncodeToString(h.Sum(nil))
	if gotSHA != wantSHA {
		_ = os.Remove(tmpPath)
		return "", fmt.Errorf("SHA256 mismatch: expected %s got %s", wantSHA, gotSHA)
	}
	if err := os.Rename(tmpPath, finalPath); err != nil {
		_ = os.Remove(tmpPath)
		return "", err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	var updated Manifest
	matched := false
	for i := range s.items {
		if s.items[i].ID == id {
			if !strings.EqualFold(s.items[i].SHA256, gotSHA) || CanonicalManifestSHA256(s.items[i]) != wantMSHA {
				return "", fmt.Errorf("模型清单在上传期间已变更为新版本 (%s)，拒绝覆盖", s.items[i].SHA256)
			}
			s.items[i].ModelFile = versionedName
			s.items[i].SHA256 = gotSHA
			s.items[i].ManifestSHA256 = CanonicalManifestSHA256(s.items[i])
			s.items[i].HasWeights = true
			s.items[i].TrialStatus = "权重已按内容版本落盘并通过 SHA256（位于候选区，待 NPU 试跑验证）"
			updated = s.items[i]
			matched = true
			break
		}
	}
	if !matched {
		return "", errors.New("model manifest not found after upload")
	}
	if err := s.writeModelManifestFile(updated); err != nil {
		return "", fmt.Errorf("同步写入候选清单失败: %w", err)
	}
	if err := s.persistLocked(); err != nil {
		return "", err
	}
	return gotSHA, nil
}

func (s *Store) Delete(id, activeID string) error {
	if id == activeID {
		return errors.New("cannot delete currently active model")
	}
	targetDir, err := s.resolveModelDir(id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	next := make([]Manifest, 0, len(s.items))
	found := false
	for _, m := range s.items {
		if m.ID == id {
			found = true
			continue
		}
		next = append(next, m)
	}
	if !found {
		return errors.New("model not found")
	}
	if err := os.RemoveAll(targetDir); err != nil {
		return fmt.Errorf("删除模型目录失败: %w", err)
	}
	s.items = next
	return s.persistLocked()
}

func (s *Store) persistLocked() error {
	raw, err := json.MarshalIndent(s.items, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.idxPath + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o640); err != nil {
		return err
	}
	return os.Rename(tmp, s.idxPath)
}
