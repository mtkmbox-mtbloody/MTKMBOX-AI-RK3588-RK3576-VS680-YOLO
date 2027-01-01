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
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func sampleGraph(size, box, n, step int) map[string]any {
	var ts, edges []any
	add := func(c, d int) {
		id := len(ts)
		ts = append(ts, map[string]any{"tensor_id": id, "size": []int{1, c, d, d}, "dtype": map[string]string{"vx_type": "int8"}})
		side, index := "output", id-1
		if id == 0 {
			side, index = "input", 0
		}
		edges = append(edges, map[string]any{"left": side, "left_tensor_id": index, "right": "norm_tensor", "right_tensor_id": id})
	}
	add(3, size)
	for _, d := range []int{size / 8, size / 16, size / 32} {
		add(box, d)
		add(n, d)
		if step == 3 {
			add(1, d)
		}
	}
	return map[string]any{"input_num": 1, "output_num": step * 3, "target_platform": []string{"rk3588"}, "norm_tensor": ts, "graph": edges}
}
func TestRKNNImportLayout(t *testing.T) {
	path := filepath.Join(t.TempDir(), "demo_0a1b2c3d4e5f.rknn.baiduyun.p.rknn")
	read := func(m map[string]any) *rknnLayout {
		b, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		h := make([]byte, 80)
		copy(h, "RKNN")
		h[8] = 6
		h[16] = 8
		binary.LittleEndian.PutUint64(h[72:], uint64(len(b)))
		if err = os.WriteFile(path, append(h, b...), 0600); err != nil {
			t.Fatal(err)
		}
		return inspectRKNN(path)
	}
	for _, tc := range []struct {
		box, n, step int
		layout       string
	}{
		{64, 6, 3, "yolov8_dfl_3branch_score_sum"}, {64, 80, 2, "yolov8_dfl_3branch"},
		{4, 6, 3, "yolo26_direct_3branch_score_sum"}, {4, 1, 2, "yolo26_direct_3branch"}} {
		g := sampleGraph(320, tc.box, tc.n, tc.step)
		a := g["norm_tensor"].([]any)
		a[1], a[2] = a[2], a[1]
		got := read(g)
		if got == nil || got.layout != tc.layout || got.size != 320 || got.count != tc.n {
			t.Fatal(tc, got)
		}
		if got.validate("auto", "", 320) != nil || got.validate("bad", "", 320) == nil || got.validate("auto", "a,b,c", 320) == nil {
			t.Fatal("layout/count guard")
		}
		if tc.n == 6 {
			labels, named := got.labels(path)
			if !named || strings.Join(labels, ",") != "a,b,c,d,e,f" {
				t.Fatal(labels)
			}
		}
	}
	for _, step := range []int{2, 3} {
		g := sampleGraph(160, 64, 6, step)
		got := read(g)
		if got == nil || got.size != 160 || got.preview(path, "yolov8")["input_size"] != 160 {
			t.Fatalf("160x160 with %d outputs: %+v", 3*step, got)
		}
		if got.validate("auto", "", 160) != nil || got.validate(got.layout, "", 320) == nil {
			t.Fatal("RKNN fixed input size mismatch was not enforced")
		}
		// The final stride-32 branch must have a 5x5 grid at 160x160.
		g["norm_tensor"].([]any)[2*step+1].(map[string]any)["size"] = []int{1, 64, 10, 10}
		if read(g) != nil {
			t.Fatal("160x160 with a 10x10 stride-32 grid accepted")
		}
	}
	for _, size := range []int{128, 176, 1312} {
		if read(sampleGraph(size, 64, 6, 2)) != nil {
			t.Fatalf("invalid RKNN dimension %d accepted", size)
		}
	}
	g := sampleGraph(320, 64, 6, 3)
	g["norm_tensor"].([]any)[9].(map[string]any)["size"] = []int{1, 1, 20, 20}
	if read(g) != nil {
		t.Fatal("wrong score grid accepted")
	}
	g = sampleGraph(320, 64, 6, 3)
	g["graph"].([]any)[3].(map[string]any)["left_tensor_id"] = 0
	if read(g) != nil {
		t.Fatal("duplicate accepted")
	}
	if err := os.Truncate(path, 75); err != nil || inspectRKNN(path) != nil {
		t.Fatal("truncated file accepted")
	}
}
