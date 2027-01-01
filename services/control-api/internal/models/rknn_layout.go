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
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// Read the bounded JSON trailer in RKNN v6 files. This is a preflight hint,
// never a substitute for validating the actual tensors on the NPU.
type rknnLayout struct {
	size, count, outputs int
	layout, precision    string
}
type rknnGraph struct {
	Inputs  int      `json:"input_num"`
	Outputs int      `json:"output_num"`
	Targets []string `json:"target_platform"`
	Tensors []struct {
		ID    *int  `json:"tensor_id"`
		Size  []int `json:"size"`
		Dtype struct {
			Type string `json:"vx_type"`
		} `json:"dtype"`
	} `json:"norm_tensor"`
	Graph []struct {
		Side  string `json:"left"`
		Index *int   `json:"left_tensor_id"`
		Kind  string `json:"right"`
		ID    *int   `json:"right_tensor_id"`
	} `json:"graph"`
}

func inspectRKNN(path string) *rknnLayout {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || st.Size() < 80 {
		return nil
	}
	var header [24]byte
	if _, err = f.ReadAt(header[:], 0); err != nil || string(header[:8]) != "RKNN\x00\x00\x00\x00" || binary.LittleEndian.Uint64(header[8:]) != 6 {
		return nil
	}
	length := binary.LittleEndian.Uint64(header[16:])
	if length > uint64(st.Size()-72) {
		return nil
	}
	pos := 64 + int64(length)
	var n [8]byte
	if _, err = f.ReadAt(n[:], pos); err != nil {
		return nil
	}
	size := binary.LittleEndian.Uint64(n[:])
	if size == 0 || size > 1<<20 || size != uint64(st.Size()-pos-8) {
		return nil
	}
	buf := make([]byte, size)
	if _, err = f.ReadAt(buf, pos+8); err != nil {
		return nil
	}
	var graph rknnGraph
	if json.Unmarshal(buf, &graph) != nil {
		return nil
	}
	return graph.detect()
}

func (g *rknnGraph) detect() *rknnLayout {
	if len(g.Targets) != 1 || g.Targets[0] != "rk3588" || g.Inputs != 1 || (g.Outputs != 6 && g.Outputs != 9) || len(g.Graph) != 1+g.Outputs {
		return nil
	}
	ids := map[int]int{}
	for i, t := range g.Tensors {
		if t.ID == nil || *t.ID < 0 {
			return nil
		}
		if _, dup := ids[*t.ID]; dup {
			return nil
		}
		ids[*t.ID] = i
	}
	shapes := make([][]int, len(g.Graph))
	typ := ""
	for _, edge := range g.Graph {
		if edge.Index == nil || edge.ID == nil || edge.Kind != "norm_tensor" {
			return nil
		}
		slot := 0
		if edge.Side == "output" && *edge.Index >= 0 && *edge.Index < g.Outputs {
			slot = *edge.Index + 1
		} else if edge.Side != "input" || *edge.Index != 0 {
			return nil
		}
		i, ok := ids[*edge.ID]
		if !ok || shapes[slot] != nil {
			return nil
		}
		delete(ids, *edge.ID)
		t := g.Tensors[i]
		if len(t.Size) != 4 || t.Size[0] != 1 {
			return nil
		}
		shapes[slot] = t.Size
		if t.Dtype.Type != "int8" && t.Dtype.Type != "float16" {
			return nil
		}
		if typ == "" {
			typ = t.Dtype.Type
		} else if typ != t.Dtype.Type {
			return nil
		}
	}
	in := shapes[0]
	size := in[2]
	if in[1] != 3 || size != in[3] || !validModelDimension(size) {
		return nil
	}
	box, count := shapes[1][1], shapes[2][1]
	if count < 1 || count > 1000 || (box != 64 && box != 4) {
		return nil
	}
	step := g.Outputs / 3
	for i, t := range shapes[1:] {
		side := size / (8 << (i / step))
		if t[1] != [3]int{box, count, 1}[i%step] || t[2] != side || t[3] != side {
			return nil
		}
	}
	layout := "yolov8_dfl_3branch"
	if box == 4 {
		layout = "yolo26_direct_3branch"
	}
	if step == 3 {
		layout += "_score_sum"
	}
	if typ == "float16" {
		typ = "fp16"
	}
	return &rknnLayout{size, count, g.Outputs, layout, typ}
}

func (m *rknnLayout) compatibleArch(arch string) string {
	if strings.HasPrefix(m.layout, "yolov8_") {
		switch arch {
		case "yolov8", "yolov9", "yolo11", "yolo12":
			return arch
		}
		return "yolov8"
	}
	if arch == "yolov6" {
		return arch
	}
	return "yolo26"
}

// Only suggest labels when the filename gives a complete ordered list.
var numberedNames = regexp.MustCompile(`([0-9]+)([\p{L}]+)`)

func (m *rknnLayout) labels(name string) ([]string, bool) {
	stem := strings.Split(strings.ToLower(filepath.Base(name)), ".rknn")[0]
	start := strings.LastIndexAny(stem, "_-")
	labels := []string{}
	rest := stem[start+1:]
	for _, match := range numberedNames.FindAllStringSubmatch(rest, -1) {
		if !strings.HasPrefix(rest, match[0]) || match[1] != strconv.Itoa(len(labels)) {
			break
		}
		labels = append(labels, match[2])
		rest = rest[len(match[0]):]
	}
	if rest == "" && len(labels) == m.count {
		return labels, true
	}
	labels = make([]string, m.count)
	for i := range labels {
		labels[i] = fmt.Sprintf("class_%d", i)
	}
	return labels, false
}
func (m *rknnLayout) preview(name, arch string) map[string]any {
	labels, named := m.labels(name)
	note := fmt.Sprintf("已识别 %d 个输出、%d 类，使用 %s。", m.outputs, m.count, m.layout)
	if named {
		note += "类别名取自文件名，请核对顺序。"
	} else {
		note += "类别名为占位符，请按训练顺序修改或选择预设。"
	}
	return map[string]any{"ok": true, "format": "rknn", "source": "rknn_graph", "input_size": m.size, "output_layout": m.layout, "precision": m.precision, "arch": m.compatibleArch(arch), "num_classes": m.count, "classes": labels, "note": note}
}
func (m *rknnLayout) validate(layout, classes string, size int) error {
	if layout != "auto" && layout != m.layout {
		return fmt.Errorf("检测到 %d 个输出，布局应为 %s，请选择自动识别", m.outputs, m.layout)
	}
	if size != m.size {
		return fmt.Errorf("该模型的输入边长为 %d，请重新选择", m.size)
	}
	n := 0
	for _, c := range strings.FieldsFunc(classes, func(r rune) bool { return r == ',' || r == '\n' }) {
		if strings.TrimSpace(c) != "" {
			n++
		}
	}
	if n != 0 && n != m.count {
		return fmt.Errorf("模型有 %d 类，当前填写了 %d 类，请按训练顺序填写", m.count, n)
	}
	return nil
}
