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
	"os"
	"path/filepath"
	"testing"
)

func TestStoreAtomicUpdateAndRollback(t *testing.T) {
	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "config.json")
	defBytes, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "deploy", "config", "default.json"))
	if err != nil {
		t.Fatalf("read default.json: %v", err)
	}
	if err := os.WriteFile(cfgFile, defBytes, 0o640); err != nil {
		t.Fatalf("write temp config: %v", err)
	}
	store, err := NewStore(cfgFile)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	orig := store.Get()
	origConf := orig.Detection.ConfidenceThreshold

	next := orig
	next.Detection.ConfidenceThreshold = 0.72
	saved, err := store.UpdateAtomic(next)
	if err != nil {
		t.Fatalf("UpdateAtomic: %v", err)
	}
	if saved.ConfigVersion != orig.ConfigVersion+1 {
		t.Fatalf("expected bumped config_version")
	}

	rolled, err := store.Rollback()
	if err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	if rolled.Detection.ConfidenceThreshold != origConf {
		t.Fatalf("expected rolled confidence %v, got %v", origConf, rolled.Detection.ConfidenceThreshold)
	}
}

func TestIndependentNetworkRollbackAndValidation(t *testing.T) {
	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "config.json")
	defBytes, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "deploy", "config", "default.json"))
	if err != nil {
		t.Fatalf("read default.json: %v", err)
	}
	if err := os.WriteFile(cfgFile, defBytes, 0o640); err != nil {
		t.Fatalf("write temp config: %v", err)
	}
	store, err := NewStore(cfgFile)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	origHost := store.Get().Network.Hostname

	// R09: 修改主机名保存后，倒计时期间又修改检测阈值 -> 独立网络回滚必须恢复原主机名且保留新阈值
	c1 := store.Get()
	c1.Network.Hostname = "aiyolo-unconfirmed"
	if _, err := store.UpdateAtomic(c1); err != nil {
		t.Fatalf("update hostname: %v", err)
	}
	c2 := store.Get()
	c2.Detection.ConfidenceThreshold = 0.61
	if _, err := store.UpdateAtomic(c2); err != nil {
		t.Fatalf("update confidence during network countdown: %v", err)
	}
	rolled, err := store.RollbackNetworkOnly()
	if err != nil {
		t.Fatalf("RollbackNetworkOnly: %v", err)
	}
	if rolled.Network.Hostname != origHost {
		t.Fatalf("expected hostname restored to %q, got %q", origHost, rolled.Network.Hostname)
	}
	if rolled.Detection.ConfidenceThreshold != 0.61 {
		t.Fatalf("expected non-network confidence 0.61 preserved, got %v", rolled.Detection.ConfidenceThreshold)
	}

	// R12 + 320x320 center_px + R14
	c3 := store.Get()
	c3.Vision.NpuCoreMask = "core0_1_2"
	c3.Detection.Roi = RoiConfig{Mode: "center_px", PixelWidth: 320, PixelHeight: 320}
	saved, err := store.UpdateAtomic(c3)
	if err != nil {
		t.Fatalf("expected core0_1_2 and center_px to validate: %v", err)
	}
	if saved.Vision.NpuCoreMask != "core0_1_2" {
		t.Fatalf("unexpected normalized core mask: %s", saved.Vision.NpuCoreMask)
	}

	circle := store.Get()
	circle.Mtkmbox.Triggers = []MtkmboxTrigger{{ID: "circle", Button: "side1", Enabled: true, Edge: "while_held", Action: "circle_test"}}
	if err := Validate(&circle); err != nil {
		t.Fatal(err)
	}
	circle.Mtkmbox.Triggers[0].Edge = "on_press"
	if Validate(&circle) == nil {
		t.Fatal("circle must require hold")
	}
	circle.Mtkmbox.Triggers[0].Edge = "while_held"
	circle.Mtkmbox.Triggers[0].Target = "raw"
	if Validate(&circle) == nil {
		t.Fatal("circle must reject custom serial parameters")
	}

	cBadAct := store.Get()
	cBadAct.Mtkmbox.Triggers = append(cBadAct.Mtkmbox.Triggers, MtkmboxTrigger{
		ID: "bad", Name: "unsupported", Enabled: true, Button: "side2", Edge: "on_press", Action: "local_webhook",
	})
	if _, err := store.UpdateAtomic(cBadAct); err == nil {
		t.Fatalf("expected enabled unsupported trigger action to be rejected")
	}
}

func TestProtectedFieldsOnRollbackAndCheck_T07(t *testing.T) {
	dir := t.TempDir()
	cfgFile := filepath.Join(dir, "config.json")
	defBytes, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "deploy", "config", "default.json"))
	if err != nil {
		t.Fatalf("read default.json: %v", err)
	}
	if err := os.WriteFile(cfgFile, defBytes, 0o640); err != nil {
		t.Fatalf("write temp config: %v", err)
	}
	store, err := NewStore(cfgFile)
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	// 1. 模拟历史旧配置曾关闭首绑 (false)，切为 true 后再回滚，绝不可重新变成 false
	fVal := false
	tVal := true
	cOld := store.Get()
	cOld.System.RequireFirstBootEdid = &fVal
	if _, err := store.UpdateAtomic(cOld); err != nil {
		t.Fatalf("write legacy false cfg: %v", err)
	}
	cEnforced := store.Get()
	cEnforced.System.RequireFirstBootEdid = &tVal
	cEnforced.Detection.ConfidenceThreshold = 0.55
	if _, err := store.UpdateAtomic(cEnforced); err != nil {
		t.Fatalf("enable require_first_boot_edid: %v", err)
	}
	rolled1, err := store.Rollback()
	if err != nil {
		t.Fatalf("Rollback after enabling require_first_boot_edid: %v", err)
	}
	if !RequireFirstBootEnabled(rolled1) {
		t.Fatalf("T07 failed: rollback downgraded require_first_boot_edid back to false")
	}

	// 2. 初次激活模型 demo320 (含完整 sha256 与 manifest_sha256) 后立刻回滚 -> 绝不可让 active_model_id 变空或丢失摘要
	shaA := "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	mshaA := "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	cModel := store.Get()
	cModel.Detection.ActiveModelID = "demo320"
	cModel.Detection.ActiveModelSHA256 = shaA
	cModel.Detection.ActiveModelManifestSHA256 = mshaA
	cModel.Detection.ConfidenceThreshold = 0.66
	if _, err := store.UpdateAtomic(cModel); err != nil {
		t.Fatalf("activate model in config: %v", err)
	}
	rolled2, err := store.Rollback()
	if err != nil {
		t.Fatalf("Rollback after model activation: %v", err)
	}
	if rolled2.Detection.ActiveModelID != "demo320" || rolled2.Detection.ActiveModelSHA256 != shaA || rolled2.Detection.ActiveModelManifestSHA256 != mshaA {
		t.Fatalf("T07/F06 failed: rollback altered active model: id=%q sha=%q msha=%q", rolled2.Detection.ActiveModelID, rolled2.Detection.ActiveModelSHA256, rolled2.Detection.ActiveModelManifestSHA256)
	}

	// 3. CheckProtectedFields 统一拦截修改模型（ID / 权重摘要 / 清单摘要）与关闭首绑
	cur := store.Get()
	badModel := cur
	badModel.Detection.ActiveModelID = "other"
	if code, err := CheckProtectedFields(cur, badModel); err == nil || code != 400 {
		t.Fatalf("expected 400 on active_model_id change, got code=%d err=%v", code, err)
	}
	badManifest := cur
	badManifest.Detection.ActiveModelManifestSHA256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
	if code, err := CheckProtectedFields(cur, badManifest); err == nil || code != 400 {
		t.Fatalf("expected 400 on active_model_manifest_sha256 change, got code=%d err=%v", code, err)
	}
	badEdid := cur
	badEdid.System.RequireFirstBootEdid = &fVal
	if code, err := CheckProtectedFields(cur, badEdid); err == nil || code != 403 {
		t.Fatalf("expected 403 on disabling require_first_boot_edid, got code=%d err=%v", code, err)
	}
}

func TestFactoryInferenceAndManualProfilesSurviveRestart(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "deploy", "config", "default.json"))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, data, 0o640); err != nil {
		t.Fatal(err)
	}
	store, err := NewStore(path)
	if err != nil {
		t.Fatal(err)
	}
	cfg := store.Get()
	v := cfg.Vision
	if v.InferenceMode != "multi_core" || v.WorkerThreads != 3 || v.OutOfOrderPolicy != "drop_stale" || v.TargetFpsLimit != 0 {
		t.Fatal("unexpected RK3588 factory inference profile")
	}
	for _, choice := range []struct {
		mode, policy string
		workers, fps int
	}{{"single_core", "drop_stale", 1, 60}, {"multi_core", "reorder_strict", 2, 90}, {"multi_core", "drop_stale", 3, 0}} {
		cfg.Vision.InferenceMode, cfg.Vision.WorkerThreads = choice.mode, choice.workers
		cfg.Vision.OutOfOrderPolicy, cfg.Vision.TargetFpsLimit = choice.policy, choice.fps
		if _, err := store.UpdateAtomic(cfg); err != nil {
			t.Fatal(err)
		}
		store, err = NewStore(path)
		if err != nil {
			t.Fatal(err)
		}
		cfg = store.Get()
		got := cfg.Vision
		if got.InferenceMode != choice.mode || got.WorkerThreads != choice.workers || got.OutOfOrderPolicy != choice.policy || got.TargetFpsLimit != choice.fps {
			t.Fatalf("manual settings lost after reopening config: %v", choice)
		}
		wire, err := json.Marshal(got)
		if err != nil {
			t.Fatal(err)
		}
		var fields map[string]any
		if json.Unmarshal(wire, &fields) != nil || fields["target_fps_limit"] != float64(choice.fps) {
			t.Fatal("target_fps_limit must remain visible even when zero")
		}
	}
}
