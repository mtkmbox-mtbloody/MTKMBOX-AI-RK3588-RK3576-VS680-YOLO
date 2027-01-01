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
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRegisterAndVerifyWeightsSHA256(t *testing.T) {
	s, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	payload := []byte("fake-rknn-bytes-for-hash-check")
	sum := sha256.Sum256(payload)
	hexSum := hex.EncodeToString(sum[:])

	m := Manifest{
		SchemaVersion:  "1.0",
		ID:             "test-v8",
		Name:           "Test",
		Arch:           "yolov8",
		ModelFile:      "test.rknn",
		SHA256:         hexSum,
		TargetPlatform: "rk3588",
		Input: InputSpec{
			Width: 640, Height: 640, Channels: 3, ColorOrder: "RGB", Dtype: "uint8",
		},
		Quantization:   QuantSpec{Mode: "int8_asymmetric_u8", CalibrationDataset: "cal"},
		OutputLayout:   "yolov8_dfl_3branch",
		DecoderVersion: "yolov8_dfl_v1",
		Classes:        []string{"person"},
	}
	if _, errs := s.RegisterManifest(m); len(errs) > 0 {
		t.Fatalf("expected valid manifest, got: %v", errs)
	}
	if _, err := s.SaveWeightsStream("test-v8", bytes.NewReader([]byte("corrupted"))); err == nil {
		t.Fatalf("expected SHA256 mismatch error")
	}
	if _, err := s.SaveWeightsStream("test-v8", bytes.NewReader(payload)); err != nil {
		t.Fatalf("expected valid weight save, got: %v", err)
	}
	if _, sha, err := s.VerifyCompletePackage("test-v8"); err != nil || sha != hexSum {
		t.Fatalf("expected VerifyCompletePackage to pass with manifest.json + weights, got err=%v sha=%s", err, sha)
	}
	if err := s.Delete("test-v8", "test-v8"); err == nil {
		t.Fatalf("should reject deleting active model")
	}
}

func TestModelIDBoundaryAndDeleteSafety(t *testing.T) {
	s, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	for _, bad := range []string{".", "..", ".uploads", ".hidden", "a..b", "foo/bar", "index.json", "-leading-dash"} {
		if IsValidModelID(bad) {
			t.Fatalf("expected IsValidModelID(%q) == false", bad)
		}
		if err := s.Delete(bad, ""); err == nil {
			t.Fatalf("expected Delete(%q) to fail", bad)
		}
	}
}

func TestValidateMultiYoloArchsAndAnchors(t *testing.T) {
	base := Manifest{
		SchemaVersion:  "1.0",
		ID:             "y26-test",
		Name:           "YOLO26n",
		Arch:           "yolo26",
		ModelFile:      "y26.rknn",
		SHA256:         "0000000000000000000000000000000000000000000000000000000000000000",
		TargetPlatform: "rk3588",
		Input:          InputSpec{Width: 640, Height: 640, Channels: 3, ColorOrder: "RGB", Dtype: "uint8"},
		Quantization:   QuantSpec{Mode: "fp16", CalibrationDataset: ""},
		OutputLayout:   "yolo26_direct_3branch",
		DecoderVersion: "yolo26_direct_v1",
		Classes:        []string{"person", "target"},
	}
	if errs := ValidateManifest(&base); len(errs) > 0 {
		t.Fatalf("expected valid yolo26 manifest, got: %v", errs)
	}
	for _, n := range []int{160, 192, 320, 640, 1280} {
		m := base
		m.Input.Width, m.Input.Height = n, n
		if errs := ValidateManifest(&m); len(errs) != 0 {
			t.Fatalf("valid input %dx%d rejected: %v", n, n, errs)
		}
	}
	for _, n := range []int{128, 159, 161, 176, 1312} {
		m := base
		m.Input.Width, m.Input.Height = n, n
		if errs := ValidateManifest(&m); len(errs) != 2 {
			t.Fatalf("expected width and height errors for %d, got %v", n, errs)
		}
	}
	y5 := base
	y5.ID = "y5-test"
	y5.Arch = "yolov5"
	y5.OutputLayout = "yolov5_anchor_3branch"
	y5.DecoderVersion = "yolov5_v1"
	y5.Anchors = [][]float64{{10, 13, 16, 30, 33, 23}, {30, 61, 62, 45, 59, 119}, {116, 90, 156, 198, 373, 326}}
	if errs := ValidateManifest(&y5); len(errs) > 0 {
		t.Fatalf("expected valid yolov5 anchor manifest, got: %v", errs)
	}
	y5.Anchors = [][]float64{{10, 13}}
	if errs := ValidateManifest(&y5); len(errs) == 0 {
		t.Fatalf("expected invalid anchors length error")
	}
}

func TestVerifyCompletePackageRejectsCorruptedDiskManifestAndPreservesImmutableWeights_R05(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	pA := []byte("RKNN_VERSION_A_PAYLOAD")
	sumA := sha256.Sum256(pA)
	shaA := hex.EncodeToString(sumA[:])

	pB := []byte("RKNN_VERSION_B_PAYLOAD_LONGER")
	sumB := sha256.Sum256(pB)
	shaB := hex.EncodeToString(sumB[:])

	m := Manifest{
		SchemaVersion: "1.0", ID: "ver-test", Name: "VerA", Arch: "yolov8",
		ModelFile: "model.rknn", SHA256: shaA, TargetPlatform: "rk3588",
		Input: InputSpec{Width: 320, Height: 320, Channels: 3, ColorOrder: "RGB", Dtype: "uint8"},
		Quantization: QuantSpec{Mode: "int8"}, OutputLayout: "yolov8_dfl_3branch",
		DecoderVersion: "yolov8_dfl_v1", Classes: []string{"person"},
	}
	if _, errs := s.RegisterManifest(m); len(errs) > 0 {
		t.Fatalf("RegisterManifest A: %v", errs)
	}
	if _, err := s.SaveWeightsStream("ver-test", bytes.NewReader(pA)); err != nil {
		t.Fatalf("SaveWeightsStream A: %v", err)
	}
	if err := s.MarkConfirmedActive("ver-test"); err != nil {
		t.Fatalf("MarkConfirmedActive: %v", err)
	}
	mAFound, _ := s.Find("ver-test")
	fileA := filepath.Join(dir, "ver-test", mAFound.ModelFile)

	// 1. 磁盘 manifest.json 被替换为空 JSON 对象 {} -> VerifyCompletePackage 必须拒绝
	mPath := filepath.Join(dir, "ver-test", "manifest.json")
	origRaw, err := os.ReadFile(mPath)
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	if err := os.WriteFile(mPath, []byte("{}"), 0o640); err != nil {
		t.Fatalf("corrupt manifest: %v", err)
	}
	if _, _, err := s.VerifyCompletePackage("ver-test"); err == nil {
		t.Fatalf("expected VerifyCompletePackage to reject empty disk manifest.json")
	}
	if err := os.WriteFile(mPath, origRaw, 0o640); err != nil {
		t.Fatalf("restore manifest: %v", err)
	}

	// 2. 同 ID 上传新权重 B：必须落盘独立内容版本文件，旧文件 A 字节完整保留
	mB := m
	mB.Name = "VerB"
	mB.SHA256 = shaB
	mB.ModelFile = "model.rknn"
	if _, errs := s.RegisterManifest(mB); len(errs) > 0 {
		t.Fatalf("RegisterManifest B: %v", errs)
	}
	if _, err := s.SaveWeightsStream("ver-test", bytes.NewReader(pB)); err != nil {
		t.Fatalf("SaveWeightsStream B: %v", err)
	}
	mBFound, _ := s.Find("ver-test")
	if mBFound.ModelFile == mAFound.ModelFile {
		t.Fatalf("expected distinct versioned filename for B, got same %q", mBFound.ModelFile)
	}
	gotA, err := os.ReadFile(fileA)
	if err != nil || !bytes.Equal(gotA, pA) {
		t.Fatalf("version A weights file was not preserved intact: err=%v", err)
	}
	restored, ok, err := s.RestoreConfirmedActive("ver-test")
	if err != nil || !ok || !strings.EqualFold(restored.SHA256, shaA) {
		t.Fatalf("RestoreConfirmedActive expected A (%s), got ok=%v sha=%s err=%v", shaA, ok, restored.SHA256, err)
	}
}

func TestSameIDCandidateIsolationAndRealHashRollback_T03(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	pA := []byte("RKNN_CONFIRMED_A_320_BYTES")
	sumA := sha256.Sum256(pA)
	shaA := hex.EncodeToString(sumA[:])
	pB := []byte("RKNN_CANDIDATE_B_320_DIFFERENT")
	sumB := sha256.Sum256(pB)
	shaB := hex.EncodeToString(sumB[:])

	// 1. 确认版本 A
	mA := Manifest{
		SchemaVersion: "1.0", ID: "demo320", Name: "DemoA", Arch: "yolov8",
		ModelFile: "demo320.rknn", SHA256: shaA, TargetPlatform: "rk3588",
		Input: InputSpec{Width: 320, Height: 320, Channels: 3, ColorOrder: "RGB", Dtype: "uint8"},
		Quantization: QuantSpec{Mode: "int8"}, OutputLayout: "yolov8_dfl_3branch",
		DecoderVersion: "yolov8_dfl_v1", Classes: []string{"person"},
	}
	if _, errs := s.RegisterManifest(mA); len(errs) > 0 {
		t.Fatalf("RegisterManifest A: %v", errs)
	}
	if _, err := s.SaveWeightsStream("demo320", bytes.NewReader(pA)); err != nil {
		t.Fatalf("SaveWeightsStream A: %v", err)
	}
	pkgA, _, err := s.VerifyCompletePackage("demo320")
	if err != nil {
		t.Fatalf("VerifyCompletePackage A: %v", err)
	}
	if err := s.CommitConfirmedManifest(pkgA); err != nil {
		t.Fatalf("CommitConfirmedManifest A: %v", err)
	}

	// 2. 模拟 convert-upload 暂存目录导入同 ID 的 B -> 绝不覆盖 A 的权重、confirmed_manifest.json 与正式 manifest.json
	stagedRoot := t.TempDir()
	stagedDir := filepath.Join(stagedRoot, "demo320")
	if err := os.MkdirAll(stagedDir, 0o750); err != nil {
		t.Fatalf("mkdir staged: %v", err)
	}
	if err := os.WriteFile(filepath.Join(stagedDir, "demo320_"+shaB[:12]+".rknn"), pB, 0o640); err != nil {
		t.Fatalf("write staged B: %v", err)
	}
	mBJson := `{"schema_version":"1.0","id":"demo320","name":"DemoB","arch":"yolov8","model_file":"demo320_` + shaB[:12] + `.rknn","sha256":"` + shaB + `","target_platform":"rk3588","input":{"width":320,"height":320,"channels":3,"color_order":"RGB","dtype":"uint8"},"quantization":{"mode":"int8"},"output_layout":"yolov8_dfl_3branch","decoder_version":"yolov8_dfl_v1","classes":["person"]}`
	if err := os.WriteFile(filepath.Join(stagedDir, "candidate_manifest.json"), []byte(mBJson), 0o640); err != nil {
		t.Fatalf("write staged manifest B: %v", err)
	}
	if _, err := s.RegisterCandidateFromDir("demo320", stagedRoot); err != nil {
		t.Fatalf("RegisterCandidateFromDir B: %v", err)
	}

	// 未切换前：confirmed_manifest.json 与正式 manifest.json 必须仍指向 A，且 A 权重内容完整！
	cmA, cmSHA, err := s.VerifyConfirmedActive("demo320")
	if err != nil || !strings.EqualFold(cmSHA, shaA) {
		t.Fatalf("confirmed active corrupted after staging B: sha=%s err=%v", cmSHA, err)
	}
	activeManifestRaw, err := os.ReadFile(filepath.Join(dir, "demo320", "manifest.json"))
	if err != nil || !strings.Contains(string(activeManifestRaw), shaA) {
		t.Fatalf("active manifest.json overwritten by unswitched candidate B: err=%v body=%s", err, string(activeManifestRaw))
	}

	// 3. 篡改 A 的权重字节 -> RestoreConfirmedActive 必须核对真实 SHA256 并报错（绝不只检查文件存在！）
	pathA := filepath.Join(dir, "demo320", cmA.ModelFile)
	if err := os.WriteFile(pathA, []byte("CORRUPTED_A_BYTES_NONEMPTY"), 0o640); err != nil {
		t.Fatalf("corrupt A: %v", err)
	}
	if _, _, err := s.RestoreConfirmedActive("demo320"); err == nil {
		t.Fatalf("expected RestoreConfirmedActive to reject corrupted A weights instead of only checking file existence")
	}
	if err := os.WriteFile(pathA, pA, 0o640); err != nil {
		t.Fatalf("repair A: %v", err)
	}
	if restored, ok, err := s.RestoreConfirmedActive("demo320"); err != nil || !ok || !strings.EqualFold(restored.SHA256, shaA) {
		t.Fatalf("expected RestoreConfirmedActive to succeed after A repaired, got ok=%v err=%v", ok, err)
	}
}

func TestSameWeightsMetadataIsolationAndLegacyProtection_F05_F06(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	pSame := []byte("RKNN_SAME_WEIGHTS_F06_320_BYTES")
	sumSame := sha256.Sum256(pSame)
	shaSame := hex.EncodeToString(sumSame[:])

	// 1. F06: 相同 ID、相同权重，先确认 classes=["person"] (RGB)，再登记候选 classes=["dog"] (RGB) 与 BGR 版本
	mPerson := Manifest{
		SchemaVersion: "1.0", ID: "demo320", Name: "DemoPerson", Arch: "yolov8",
		ModelFile: "demo320.rknn", SHA256: shaSame, TargetPlatform: "rk3588",
		Input: InputSpec{Width: 320, Height: 320, Channels: 3, ColorOrder: "RGB", Dtype: "uint8"},
		Quantization: QuantSpec{Mode: "int8"}, OutputLayout: "yolov8_dfl_3branch",
		DecoderVersion: "yolov8_dfl_v1", Classes: []string{"person"},
	}
	if _, errs := s.RegisterManifest(mPerson); len(errs) > 0 {
		t.Fatalf("RegisterManifest person: %v", errs)
	}
	if _, err := s.SaveWeightsStream("demo320", bytes.NewReader(pSame)); err != nil {
		t.Fatalf("SaveWeightsStream person: %v", err)
	}
	pkgPerson, _, err := s.VerifyCompletePackage("demo320")
	if err != nil {
		t.Fatalf("VerifyCompletePackage person: %v", err)
	}
	if err := s.CommitConfirmedManifest(pkgPerson); err != nil {
		t.Fatalf("CommitConfirmedManifest person: %v", err)
	}
	mshaPerson := pkgPerson.ManifestSHA256

	// 同 ID + 同权重，仅把类别改为 dog
	mDog := mPerson
	mDog.Name = "DemoDog"
	mDog.Classes = []string{"dog"}
	if _, errs := s.RegisterManifest(mDog); len(errs) > 0 {
		t.Fatalf("RegisterManifest dog: %v", errs)
	}
	if _, err := s.SaveWeightsStream("demo320", bytes.NewReader(pSame)); err != nil {
		t.Fatalf("SaveWeightsStream dog: %v", err)
	}
	pkgDog, _, err := s.VerifyCompletePackage("demo320")
	if err != nil {
		t.Fatalf("VerifyCompletePackage dog: %v", err)
	}
	if len(pkgDog.Classes) != 1 || pkgDog.Classes[0] != "dog" {
		t.Fatalf("F06 failed: VerifyCompletePackage returned %v instead of [dog] when weights identical", pkgDog.Classes)
	}
	if pkgDog.ManifestSHA256 == mshaPerson {
		t.Fatalf("F06 failed: person and dog produced identical manifest_sha256 %s", mshaPerson)
	}

	// 同权重再换色序 BGR -> manifest_sha256 同样独立，且已确认 revisions/<mshaPerson> 保持 person 不变
	mBGR := mDog
	mBGR.Input.ColorOrder = "BGR"
	if _, errs := s.RegisterManifest(mBGR); len(errs) > 0 {
		t.Fatalf("RegisterManifest BGR: %v", errs)
	}
	pkgBGR, _, err := s.VerifyCompletePackage("demo320")
	if err != nil {
		t.Fatalf("VerifyCompletePackage BGR: %v", err)
	}
	if pkgBGR.Input.ColorOrder != "BGR" || pkgBGR.ManifestSHA256 == pkgDog.ManifestSHA256 {
		t.Fatalf("F06 failed: BGR candidate not isolated (color=%s msha=%s)", pkgBGR.Input.ColorOrder, pkgBGR.ManifestSHA256)
	}
	// 确认 revisions/<mshaPerson> 仍精确指向 person (RGB)
	revPerson, _, err := s.VerifyConfirmedRevision("demo320", shaSame, mshaPerson)
	if err != nil || len(revPerson.Classes) != 1 || revPerson.Classes[0] != "person" || revPerson.Input.ColorOrder != "RGB" {
		t.Fatalf("F05/F06 failed: immutable revision for person lost/corrupted: %+v err=%v", revPerson, err)
	}

	// 2. F05: 模拟旧格式目录（仅有 manifest.json + 权重，尚无 confirmed_manifest.json）
	// 上传同名候选 B 绝不可覆写旧启动文件 manifest.json；MigrateLegacyActiveModel 应先验证并固定旧版 A！
	legacyDir := filepath.Join(dir, "legacy320")
	if err := os.MkdirAll(legacyDir, 0o750); err != nil {
		t.Fatalf("mkdir legacy320: %v", err)
	}
	wLegA := []byte("RKNN_LEGACY_A_BYTES")
	sLegA := sha256.Sum256(wLegA)
	shaLegA := hex.EncodeToString(sLegA[:])
	wLegB := []byte("RKNN_LEGACY_CAND_B_BYTES")
	sLegB := sha256.Sum256(wLegB)
	shaLegB := hex.EncodeToString(sLegB[:])
	if err := os.WriteFile(filepath.Join(legacyDir, "legacy.rknn"), wLegA, 0o640); err != nil {
		t.Fatalf("write legacy weights: %v", err)
	}
	legJson := `{"schema_version":"1.0","id":"legacy320","name":"LegacyA","arch":"yolov8","model_file":"legacy.rknn","sha256":"` + shaLegA + `","target_platform":"rk3588","input":{"width":320,"height":320,"channels":3,"color_order":"RGB","dtype":"uint8"},"quantization":{"mode":"int8"},"output_layout":"yolov8_dfl_3branch","decoder_version":"yolov8_dfl_v1","classes":["person"]}`
	if err := os.WriteFile(filepath.Join(legacyDir, "manifest.json"), []byte(legJson), 0o640); err != nil {
		t.Fatalf("write legacy manifest: %v", err)
	}
	// 上传候选 B 到同 ID 目录（此时尚无 confirmed_manifest.json）
	mLegB := mPerson
	mLegB.ID = "legacy320"
	mLegB.Name = "LegacyCandB"
	mLegB.ModelFile = "legacy.rknn"
	mLegB.SHA256 = shaLegB
	if _, errs := s.RegisterManifest(mLegB); len(errs) > 0 {
		t.Fatalf("RegisterManifest legacy cand B: %v", errs)
	}
	if _, err := s.SaveWeightsStream("legacy320", bytes.NewReader(wLegB)); err != nil {
		t.Fatalf("SaveWeightsStream legacy cand B: %v", err)
	}
	// 磁盘原 manifest.json 必须依然是旧版 A，绝不可被未切换候选 B 覆盖！
	rawLegMan, err := os.ReadFile(filepath.Join(legacyDir, "manifest.json"))
	if err != nil || !strings.Contains(string(rawLegMan), shaLegA) || strings.Contains(string(rawLegMan), shaLegB) {
		t.Fatalf("F05 failed: legacy manifest.json was hijacked by candidate upload B! body=%s", string(rawLegMan))
	}
	// 迁移核验必须固定旧版 A，而不是 B
	migM, migSHA, migMSHA, err := s.MigrateLegacyActiveModel("legacy320")
	if err != nil || !strings.EqualFold(migSHA, shaLegA) || migMSHA == "" || migM.Name != "LegacyA" {
		t.Fatalf("F05 failed: MigrateLegacyActiveModel did not pin LegacyA: sha=%s msha=%s err=%v", migSHA, migMSHA, err)
	}
}

func TestVerifyPackageByVersionRejectsDriftAndPartialSpec_G01(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	wB := []byte("RKNN_G01_CAND_B_WEIGHTS")
	sB := sha256.Sum256(wB)
	shaB := hex.EncodeToString(sB[:])
	wC := []byte("RKNN_G01_CAND_C_WEIGHTS_NEW")
	sC := sha256.Sum256(wC)
	shaC := hex.EncodeToString(sC[:])

	mB := Manifest{
		SchemaVersion: "1.0", ID: "demo320", Name: "CandB", Arch: "yolov8",
		ModelFile: "demo320.rknn", SHA256: shaB, TargetPlatform: "rk3588",
		Input: InputSpec{Width: 640, Height: 640, Channels: 3, ColorOrder: "BGR", Dtype: "uint8"},
		Quantization: QuantSpec{Mode: "int8"}, OutputLayout: "yolov8_dfl_3branch",
		DecoderVersion: "yolov8_dfl_v1", Classes: []string{"dog"},
	}
	regB, errs := s.RegisterManifest(mB)
	if len(errs) > 0 {
		t.Fatalf("RegisterManifest B: %v", errs)
	}
	if _, err := s.SaveWeightsStream("demo320", bytes.NewReader(wB)); err != nil {
		t.Fatalf("SaveWeightsStream B: %v", err)
	}
	mshaB := regB.ManifestSHA256

	// 1. 仅传一半版本字段或非法长度 -> ErrInvalidModelVersionSpec
	if _, _, err := s.VerifyPackageByVersion("demo320", shaB, ""); !errors.Is(err, ErrInvalidModelVersionSpec) {
		t.Fatalf("expected ErrInvalidModelVersionSpec for partial version, got %v", err)
	}
	if _, _, err := s.VerifyPackageByVersion("demo320", "badsha", mshaB); !errors.Is(err, ErrInvalidModelVersionSpec) {
		t.Fatalf("expected ErrInvalidModelVersionSpec for bad sha, got %v", err)
	}

	// 2. 精确三元组匹配 B -> 通过
	if got, gotSHA, err := s.VerifyPackageByVersion("demo320", shaB, mshaB); err != nil || gotSHA != shaB || got.ManifestSHA256 != mshaB {
		t.Fatalf("expected exact B match, got sha=%s msha=%s err=%v", gotSHA, got.ManifestSHA256, err)
	}

	// 3. 另一会话把同 ID 候选更新为 C -> 再用 B 的三元组核验必须返回 ErrCandidateVersionChanged
	mC := mB
	mC.Name = "CandC"
	mC.SHA256 = shaC
	mC.Classes = []string{"cat"}
	if _, errs := s.RegisterManifest(mC); len(errs) > 0 {
		t.Fatalf("RegisterManifest C: %v", errs)
	}
	if _, err := s.SaveWeightsStream("demo320", bytes.NewReader(wC)); err != nil {
		t.Fatalf("SaveWeightsStream C: %v", err)
	}
	if _, _, err := s.VerifyPackageByVersion("demo320", shaB, mshaB); !errors.Is(err, ErrCandidateVersionChanged) {
		t.Fatalf("expected ErrCandidateVersionChanged when candidate moved to C, got %v", err)
	}
	// List() 必须始终填充 manifest_sha256
	listed := s.List()
	if len(listed) != 1 || listed[0].ManifestSHA256 == "" {
		t.Fatalf("List() must populate manifest_sha256, got %+v", listed)
	}
}
