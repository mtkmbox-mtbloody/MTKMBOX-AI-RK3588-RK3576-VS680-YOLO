<!--
SPDX-License-Identifier: CPAL-1.0
The contents of this file are subject to the Common Public Attribution License Version 1.0 (the
“License”); you may not use this file except in compliance with the License. You may obtain a copy
of the License at https://opensource.org/license/cpal-1-0. The License is based on the Mozilla
Public License Version 1.1 but Sections 14 and 15 have been added to cover use of software over a
computer network and provide for limited attribution for the Original Developer. In addition,
Exhibit A has been modified to be consistent with Exhibit B.
Software distributed under the License is distributed on an “AS IS” basis, WITHOUT WARRANTY OF ANY
KIND, either express or implied. See the License for the specific language governing rights and
limitations under the License.
The Original Code is the original software of the MTKMBOX AIyolo edge computing system.
The Initial Developer and Original Developer is MT血手哥 (MTKMBOX).
Portions created by the Initial Developer are Copyright (c) MT血手哥. All Rights Reserved.
-->

<script setup lang="ts">
import HdmiSignalGuide from './HdmiSignalGuide.vue'
import { computed, ref } from 'vue'
import type { DetectionFrame, ModelItem, PresetConfig, RoiConfig, RuntimeConfig, StatusPayload } from '../types'
import {
  computeDraftRoiPreview,
  computeEffectiveFrameMetrics,
  makeCenter50RectRoi,
  makeCenterPx320Roi,
  makeFullRoi,
} from '../utils/roi'
import PreviewCanvas from './PreviewCanvas.vue'

const props = defineProps<{
  cfg: RuntimeConfig
  frame: DetectionFrame | null
  status: StatusPayload | null
  activeModel: ModelItem | null
  saving: boolean
}>()

const emit = defineEmits<{
  (e: 'save-cfg'): void
  (e: 'undo-cfg'): void
  (e: 'lock-track', trackId: number): void
}>()

function resetBasics() {
  props.cfg.detection.confidence_threshold = 0.25
  props.cfg.detection.nms_iou_threshold = 0.45
  props.cfg.detection.roi = makeFullRoi()
  props.cfg.preview.max_fps = 15
}

const subTab = ref<'roi' | 'engine' | 'tracker'>('roi')
const presetName = ref('')
const classQuery = ref('')
const classes = computed(() => props.activeModel?.classes ?? [])
const filteredClasses = computed(() => {
  const q = classQuery.value.trim().toLowerCase()
  return classes.value
    .map((name, idx) => ({ idx, name }))
    .filter((item) => !q || item.name.toLowerCase().includes(q) || String(item.idx) === q)
})

// T09: 严格拆分「当前生效运行帧实测（同帧 roi_px + letterbox）」与「当前草稿预估（未保存/待生效）」
const effectiveMetrics = computed(() =>
  computeEffectiveFrameMetrics(props.frame, props.status, props.cfg.detection.roi),
)

const draftSourceDims = computed(() => ({
  w: effectiveMetrics.value.sourceW ?? props.frame?.source_width ?? 1920,
  h: effectiveMetrics.value.sourceH ?? props.frame?.source_height ?? 1080,
}))

const draftRoiPx = computed(() =>
  computeDraftRoiPreview(props.cfg.detection.roi, draftSourceDims.value.w, draftSourceDims.value.h),
)

function setFullRoi() {
  props.cfg.detection.roi = makeFullRoi()
}

function setCenterPx320() {
  props.cfg.detection.roi = makeCenterPx320Roi()
  props.cfg.detection.active_preset = '320×320 居中像素裁剪'
}

function setCenter50Rect() {
  props.cfg.detection.roi = makeCenter50RectRoi()
}

function onDrawRoi(roi: RoiConfig) {
  props.cfg.detection.roi = roi
}

function toggleClass(cid: number) {
  const cur = new Set(props.cfg.detection.enabled_class_ids)
  if (cur.has(cid)) {
    cur.delete(cid)
  } else {
    cur.add(cid)
  }
  props.cfg.detection.enabled_class_ids = Array.from(cur).sort((a, b) => a - b)
}

function applyPreset(p: PresetConfig) {
  props.cfg.detection.confidence_threshold = p.confidence_threshold
  props.cfg.detection.nms_iou_threshold = p.nms_iou_threshold
  props.cfg.detection.roi = { ...p.roi }
  props.cfg.detection.enabled_class_ids = [...p.enabled_class_ids]
  props.cfg.detection.active_preset = p.name
}

function savePreset() {
  const name = presetName.value.trim()
  if (!name) return
  const next: PresetConfig = {
    name,
    confidence_threshold: props.cfg.detection.confidence_threshold,
    nms_iou_threshold: props.cfg.detection.nms_iou_threshold,
    roi: { ...props.cfg.detection.roi },
    enabled_class_ids: [...props.cfg.detection.enabled_class_ids],
  }
  props.cfg.detection.presets = [...props.cfg.detection.presets.filter((p) => p.name !== name), next]
  props.cfg.detection.active_preset = name
  presetName.value = ''
  emit('save-cfg')
}

function selectInferenceMode(mode: 'single_core' | 'multi_core') {
  const vision = props.cfg.vision
  vision.inference_mode = mode
  if (mode === 'single_core') {
    vision.worker_threads = 1
  } else if ((vision.worker_threads ?? 1) < 2) {
    vision.worker_threads = 3
  }
  vision.out_of_order_policy ??= 'drop_stale'
}

const inferenceThreads = computed({
  get: () => props.cfg.vision.inference_mode === 'multi_core' ? props.cfg.vision.worker_threads ?? 3 : 1,
  set: (count: number) => {
    selectInferenceMode(count === 1 ? 'single_core' : 'multi_core')
    props.cfg.vision.worker_threads = count
  },
})

const assignedCores = computed(() => Array.from({ length: inferenceThreads.value }, (_, i) => 'CORE' + i).join(','))
const fpsLimitLabel = computed(() => props.cfg.vision.target_fps_limit ? props.cfg.vision.target_fps_limit + ' FPS' : '不限帧')

function setPreviewResolution(val: string) {
  if (val === '640x360') {
    props.cfg.preview.width = 640
    props.cfg.preview.height = 360
  } else if (val === '960x540') {
    props.cfg.preview.width = 960
    props.cfg.preview.height = 540
  } else {
    props.cfg.preview.width = 1280
    props.cfg.preview.height = 720
  }
}

function applyTrackerProfile(profile: 'high_speed' | 'low_latency' | 'balanced') {
  if (!props.cfg.tracker) return
  if (profile === 'high_speed') {
    props.cfg.tracker.enabled = true
    props.cfg.tracker.gmc_enabled = true
    props.cfg.tracker.high_conf_threshold = 0.48
    props.cfg.tracker.low_conf_threshold = 0.12
    props.cfg.tracker.appearance_weight = 0.48
    props.cfg.tracker.max_coast_frames = 22
    props.cfg.tracker.coast_velocity_decay = 0.95
    props.cfg.tracker.reacquire_iou_min = 0.12
  } else if (profile === 'low_latency') {
    props.cfg.tracker.enabled = true
    props.cfg.tracker.gmc_enabled = false
    props.cfg.tracker.high_conf_threshold = 0.55
    props.cfg.tracker.low_conf_threshold = 0.18
    props.cfg.tracker.appearance_weight = 0.25
    props.cfg.tracker.max_coast_frames = 10
    props.cfg.tracker.coast_velocity_decay = 0.92
    props.cfg.tracker.reacquire_iou_min = 0.20
  } else {
    props.cfg.tracker.enabled = true
    props.cfg.tracker.gmc_enabled = true
    props.cfg.tracker.high_conf_threshold = 0.50
    props.cfg.tracker.low_conf_threshold = 0.12
    props.cfg.tracker.appearance_weight = 0.42
    props.cfg.tracker.max_coast_frames = 18
    props.cfg.tracker.coast_velocity_decay = 0.95
    props.cfg.tracker.reacquire_iou_min = 0.15
  }
}
</script>

<template>
  <!-- 顶部三标签切换条 -->
  <section class="card" style="padding-bottom: 10px">
    <div class="card-head" style="margin-bottom: 10px">
      <div>
        <h2 class="card-title">检测设置</h2>
      </div>
      <div class="chips">

        <button class="btn" @click="emit('undo-cfg')">撤销改动</button>
        <button class="btn primary" :disabled="saving" @click="emit('save-cfg')">
          {{ saving ? '保存中…' : '保存全部参数' }}
        </button>
      </div>
    </div>

    <div class="tabs" style="margin-bottom: 0">
      <button class="tab-btn" :class="{ active: subTab === 'roi' }" @click="subTab = 'roi'">
        区域与类别
      </button>
      <button class="tab-btn" :class="{ active: subTab === 'engine' }" @click="subTab = 'engine'">
        采集与性能
      </button>
      <button class="tab-btn" :class="{ active: subTab === 'tracker' }" @click="subTab = 'tracker'">
        目标跟踪
      </button>
    </div>
  </section>

  <!-- Tab 1: 区域与类别 -->
  <template v-if="subTab === 'roi'">
    <section class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">拖动框选检测区域</h2>
        </div>
        <div class="chips">
          <button class="btn" :class="{ primary: cfg.detection.roi.mode === 'full' }" @click="setFullRoi">全画幅</button>
          <button class="btn" :class="{ primary: cfg.detection.roi.mode === 'center_px' }" @click="setCenterPx320">居中 320×320</button>
          <button class="btn" :class="{ primary: cfg.detection.roi.mode === 'rect' }" @click="setCenter50Rect">中心 50%</button>
        </div>
      </div>
      <details class="crop-info"><summary>查看当前裁剪尺寸和输入信号</summary>
      <!-- T09: 严格分列「当前生效运行帧实测（同帧 roi_px + letterbox）」与「当前草稿预估（未保存/待生效）」 -->
      <div class="stats-grid" style="margin-bottom: 12px">
        <div class="stat-box">
          <div class="stat-label">生效帧实测 · 输入与实际 ROI 裁剪区</div>
          <div class="stat-val" style="font-size: 14px">
            <template v-if="effectiveMetrics.hasValidFrame && effectiveMetrics.roiPx">
              {{ effectiveMetrics.roiPx.width }}×{{ effectiveMetrics.roiPx.height }}
              <span style="font-size: 12px; color: var(--text-muted)">/ {{ effectiveMetrics.sourceW }}×{{ effectiveMetrics.sourceH }}</span>
            </template>
            <template v-else-if="effectiveMetrics.paused">检测已暂停</template>
            <template v-else>待核验（暂无有效运行帧）</template>
          </div>
          <div class="stat-sub">
            <template v-if="effectiveMetrics.hasValidFrame && effectiveMetrics.roiPx">
              帧 #{{ effectiveMetrics.frameId }} · 左上 ({{ effectiveMetrics.roiPx.x }}, {{ effectiveMetrics.roiPx.y }}) · {{ status?.vision.input_timing || '信号已锁定' }}
            </template>
            <template v-else>{{ effectiveMetrics.reason }}</template>
          </div>
        </div>
        <div class="stat-box">
          <div class="stat-label">生效帧实测 · 同帧模型张量与 1:1 核验</div>
          <div class="stat-val" style="font-size: 14px">
            <template v-if="effectiveMetrics.hasValidFrame">
              {{ effectiveMetrics.tensorW }}×{{ effectiveMetrics.tensorH }}
            </template>
            <template v-else-if="effectiveMetrics.paused">检测已暂停</template>
            <template v-else>待核验</template>
          </div>
          <div class="stat-sub">
            <span v-if="effectiveMetrics.exact1to1Hit === true" style="color: var(--ok)">
              1:1 像素直裁实测命中（scale=1.000, pad=0,0）
            </span>
            <span v-else-if="effectiveMetrics.exact1to1Hit === false" style="color: var(--warn)">
              非 1:1 直裁：Letterbox 缩放 scale={{ effectiveMetrics.scale?.toFixed(3) }}, pad=({{ effectiveMetrics.padX }},{{ effectiveMetrics.padY }})
            </span>
            <span v-else-if="effectiveMetrics.paused" style="color: var(--warn)">检测已暂停（旧帧已失效，不显示 1:1 命中）</span>
            <span v-else style="color: var(--text-muted)">待核验（暂无有效运行帧，不显示 1:1 命中）</span>
          </div>
        </div>
        <div class="stat-box">
          <div class="stat-label">当前草稿预估（未保存/待生效）</div>
          <div class="stat-val" style="font-size: 14px">
            {{ draftRoiPx.width }}×{{ draftRoiPx.height }}
            <span style="font-size: 12px; color: var(--text-muted)">({{ cfg.detection.roi.mode }})</span>
          </div>
          <div class="stat-sub">
            <span v-if="effectiveMetrics.draftDiffersFromEffective" style="color: var(--warn)">
              草稿 ({{ draftRoiPx.x }},{{ draftRoiPx.y }}) 与当前生效帧不同，点击保存后生效
            </span>
            <span v-else>
              预估左上 ({{ draftRoiPx.x }}, {{ draftRoiPx.y }}) · 基准 {{ draftSourceDims.w }}×{{ draftSourceDims.h }}
            </span>
          </div>
        </div>
        <div class="stat-box">
          <div class="stat-label">当前预处理路径</div>
          <div class="stat-val" style="font-size: 14px">{{ status?.vision.preprocess_path || '--' }}</div>
          <div class="stat-sub">切分辨率时自动重算 center_px 居中坐标</div>
        </div>
      </div>

      <HdmiSignalGuide :status="status" style="margin-bottom: 12px" />
        <button class="btn" @click="resetBasics">重置阈值、检测区域和预览帧率</button>
        <p class="hint">保存后生效。可用“撤销改动”放弃未保存的更改。</p>
      </details>
      <PreviewCanvas
        :frame="frame"
        :roi="cfg.detection.roi"
        :interactive="true"
        :preview-enabled="cfg.preview.enabled"
        :signal-locked="Boolean(status?.vision.signal_locked)"
        @update-roi="onDrawRoi"
      />

      <div class="ctrl-grid" style="margin-top: 14px">
        <div class="field">
          <label><span>置信度阈值</span><strong>{{ cfg.detection.confidence_threshold.toFixed(2) }}</strong></label>
          <input type="range" min="0.05" max="0.95" step="0.01" v-model.number="cfg.detection.confidence_threshold" />
          <div style="font-size: 11px; color: var(--text-muted)">误报多调高 (0.35~0.55)；远目标漏检调低 (0.18~0.25)</div>
        </div>
        <div class="field">
          <label><span>NMS IoU 阈值</span><strong>{{ cfg.detection.nms_iou_threshold.toFixed(2) }}</strong></label>
          <input type="range" min="0.10" max="0.90" step="0.01" v-model.number="cfg.detection.nms_iou_threshold" />
          <div style="font-size: 11px; color: var(--text-muted)">同目标双框调低 (0.30~0.40)；多目标重叠吞框调高 (0.50~0.65)</div>
        </div>
        <div class="field">
          <label><span>最大输出目标数</span><strong>{{ cfg.detection.max_detections }}</strong></label>
          <input type="range" min="1" max="300" step="1" v-model.number="cfg.detection.max_detections" />
        </div>
        <div class="field">
          <label>
            <span>{{ cfg.detection.roi.mode === 'center_px' ? '固定像素居中裁剪 (px)' : '当前 ROI（归一化）' }}</span>
            <span>{{ cfg.detection.roi.mode }}</span>
          </label>
          <div v-if="cfg.detection.roi.mode === 'center_px'" style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px">
            <input type="number" min="32" max="3840" step="32" v-model.number="cfg.detection.roi.pixel_width" placeholder="宽 (320)" />
            <input type="number" min="32" max="2160" step="32" v-model.number="cfg.detection.roi.pixel_height" placeholder="高 (320)" />
          </div>
          <div v-else style="font-size: 12px; font-family: var(--mono)">
            x={{ cfg.detection.roi.x.toFixed(3) }}, y={{ cfg.detection.roi.y.toFixed(3) }},
            w={{ cfg.detection.roi.width.toFixed(3) }}, h={{ cfg.detection.roi.height.toFixed(3) }}
          </div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">类别与预设 · 共 {{ classes.length }} 类</h2>
        </div>
        <input
          v-if="classes.length > 12"
          v-model="classQuery"
          type="text"
          placeholder="搜索类别名或编号..."
          style="padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-2); font-size: 12px; max-width: 180px"
        />
      </div>
      <div class="chips" style="margin-bottom: 12px; max-height: 160px; overflow-y: auto">
        <button
          class="tab-btn"
          :class="{ active: cfg.detection.enabled_class_ids.length === 0 }"
          @click="cfg.detection.enabled_class_ids = []"
        >
          全部类别
        </button>
        <button
          v-for="item in filteredClasses"
          :key="`${item.idx}-${item.name}`"
          class="tab-btn"
          :class="{ active: cfg.detection.enabled_class_ids.includes(item.idx) }"
          @click="toggleClass(item.idx)"
        >
          {{ item.idx }}: {{ item.name }}
        </button>
      </div>

      <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center">
        <button
          v-for="p in cfg.detection.presets"
          :key="p.name"
          class="btn"
          :class="{ primary: cfg.detection.active_preset === p.name }"
          @click="applyPreset(p)"
        >
          {{ p.name }}
        </button>
        <input
          type="text"
          v-model="presetName"
          placeholder="新预设名称"
          style="padding: 7px 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--card-2); max-width: 180px"
        />
        <button class="btn" @click="savePreset">保存为预设</button>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">当前帧检测结果（{{ frame?.boxes.length ?? 0 }} 个目标）</h2>
        </div>
        <div class="chips">
          <span class="chip" :class="frame?.lock_state === 'locked' ? 'ok' : frame?.lock_state === 'coasting' ? 'warn' : ''">
            锁定状态：{{ frame?.lock_state ?? 'unlocked' }} {{ frame?.locked_track_id && frame.locked_track_id > 0 ? `#${frame.locked_track_id}` : '' }}
          </span>
          <button v-if="frame?.locked_track_id && frame.locked_track_id > 0" class="btn" @click="emit('lock-track', -1)">解除锁定</button>
          <span class="chip" v-if="frame">帧 #{{ frame.frame_id }} · 信号代次 #{{ frame.signal_generation }}</span>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Track ID</th>
              <th>类别 ID</th>
              <th>类别名称</th>
              <th>置信度 / 外观</th>
              <th>原图坐标 (x1, y1, x2, y2)</th>
              <th>跟踪锁定</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="!frame || frame.boxes.length === 0">
              <td colspan="6" style="color: var(--text-muted)">当前无检出目标</td>
            </tr>
            <tr v-for="(b, idx) in frame?.boxes ?? []" :key="idx">
              <td>
                <strong>{{ b.track_id && b.track_id > 0 ? `#${b.track_id}` : '--' }}</strong>
                <span v-if="b.is_predicted" class="chip warn" style="margin-left: 4px; padding: 1px 6px; font-size: 11px">外推</span>
              </td>
              <td>{{ b.class_id }}</td>
              <td>{{ b.class_name }}</td>
              <td>
                {{ (b.score * 100).toFixed(1) }}%
                <span v-if="b.appearance_sim !== undefined && b.appearance_sim >= 0" style="color: var(--text-muted)">
                  · 相似度 {{ b.appearance_sim.toFixed(2) }}
                </span>
              </td>
              <td>({{ Math.round(b.x1) }}, {{ Math.round(b.y1) }}) → ({{ Math.round(b.x2) }}, {{ Math.round(b.y2) }})</td>
              <td>
                <button
                  v-if="b.track_id && b.track_id > 0"
                  class="btn"
                  :class="{ primary: b.is_locked_target }"
                  style="padding: 3px 8px; font-size: 11px"
                  @click="emit('lock-track', b.is_locked_target ? -1 : b.track_id)"
                >
                  {{ b.is_locked_target ? '已锁定' : '锁定' }}
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </template>

  <!-- Tab 2: 采集与性能 -->
  <template v-else-if="subTab === 'engine'">
    <section class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">推理模式</h2>
        </div>
        <button class="btn primary" :disabled="saving" @click="emit('save-cfg')">保存生效</button>
      </div>

      <div class="form-grid" style="margin-bottom: 14px">
        <button class="engine-choice" :aria-pressed="cfg.vision.inference_mode !== 'multi_core'" @click="selectInferenceMode('single_core')">
          <strong>单核顺序推理</strong>
          <span>每次处理一帧。需要降低负载或排查兼容性时可切换。</span>
        </button>
        <button class="engine-choice" :aria-pressed="cfg.vision.inference_mode === 'multi_core'" @click="selectInferenceMode('multi_core')">
          <strong>多核并发推理</strong>
          <span>RK3588 新装默认 3 线程，同时处理不同帧。实际帧率取决于输入和模型。</span>
        </button>
      </div>

      <div class="ctrl-grid">
        <div class="field">
          <label for="inference-workers"><span>推理线程数</span><strong>{{ inferenceThreads }} 线程</strong></label>
          <select id="inference-workers" v-model.number="inferenceThreads">
            <option :value="1">1 线程（顺序推理）</option>
            <option :value="2">2 线程（双核并发）</option>
            <option :value="3">3 线程（RK3588 默认）</option>
          </select>
        </div>

        <div class="field">
          <label for="inference-order"><span>多帧完成顺序</span></label>
          <select
            id="inference-order"
            v-model="cfg.vision.out_of_order_policy"
            :disabled="cfg.vision.inference_mode !== 'multi_core'"
          >
            <option value="drop_stale">丢弃过期旧帧（推荐）</option>
            <option value="reorder_strict">按帧号重排（可能增加等待）</option>
          </select>
        </div>

        <div class="field">
          <template v-if="inferenceThreads > 1">
            <label><span>并发核心分配</span></label>
            <strong>{{ assignedCores }}</strong>
            <span class="hint">每个线程使用一个 NPU 核心。</span>
          </template>
          <template v-else>
            <label for="inference-core"><span>单线程核心绑定</span></label>
            <select id="inference-core" v-model="cfg.vision.npu_core_mask">
              <option value="core0">CORE_0</option>
              <option value="core1">CORE_1</option>
              <option value="core2">CORE_2</option>
              <option value="core0_1">CORE_0_1（双核协同）</option>
              <option value="core0_1_2">CORE_0_1_2（大模型单帧三核并行）</option>
              <option value="auto">AUTO（驱动自动调度）</option>
            </select>
          </template>
        </div>

        <div class="field">
          <label for="inference-limit"><span>推理帧率上限</span><strong>{{ fpsLimitLabel }}</strong></label>
          <input id="inference-limit" type="range" min="0" max="240" step="1" v-model.number="cfg.vision.target_fps_limit" :aria-valuetext="fpsLimitLabel" />
          <span class="hint">拉到最左侧为不限帧。网页预览帧率单独设置。</span>
        </div>
      </div>

      <!-- R12: 期望配置 vs 视觉守护进程实际生效状态对照 -->
      <div class="stats-grid" style="margin-top: 12px">
        <div class="stat-box">
          <div class="stat-label">NPU 核掩码（期望 / 实际）</div>
          <div class="stat-val" style="font-size: 13px">
            {{ (status?.vision.desired_npu_core_mask || (inferenceThreads > 1 ? assignedCores : cfg.vision.npu_core_mask) || 'core0').toUpperCase() }} /
            {{ status?.vision.actual_worker_threads ? (status.vision.actual_npu_core_mask || '待确认').toUpperCase() : '待加载模型' }}
          </div>
          <div class="stat-sub">
            {{ status?.vision.core_mask_applied ? 'rknn_set_core_mask 已确认生效' : '未调用或未通过运行库核绑定确认' }}
          </div>
        </div>
        <div class="stat-box">
          <div class="stat-label">推理线程（期望 / 实际）</div>
          <div class="stat-val" style="font-size: 13px">
            {{ status?.vision.desired_worker_threads ?? inferenceThreads }} /
            {{ status?.vision.actual_worker_threads ?? 0 }} 线程
          </div>
          <div class="stat-sub">加载模型后可在这里确认实际运行的线程数。</div>
        </div>
        <div class="stat-box">
          <div class="stat-label">V4L2 缓冲深度（期望 / 实际）</div>
          <div class="stat-val" style="font-size: 13px">
            {{ status?.vision.desired_buffer_count ?? cfg.vision.buffer_count }} /
            {{ status?.vision.actual_buffer_count ?? 0 }} 帧
          </div>
          <div class="stat-sub">多核线程数变动时自动提升最低缓冲并安全重开流</div>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">采集与预览</h2>
        </div>
      </div>

      <div class="ctrl-grid" style="margin-bottom: 12px">
        <div class="field">
          <label style="cursor: pointer">
            <span>原生 INT8 阈值剪枝 (want_float=0)</span>
            <input type="checkbox" v-model="cfg.vision.native_int8_postprocess" />
          </label>
          <div style="font-size: 11px; color: var(--text-muted)">跳过 95%+ 背景网格反量化与 DFL Softmax</div>
        </div>
        <div class="field">
          <label style="cursor: pointer">
            <span>RGA 2D 硬件缩放/色域转换</span>
            <input type="checkbox" v-model="cfg.vision.use_rga" />
          </label>
          <div style="font-size: 11px; color: var(--text-muted)">避免 CPU 软缩放拖慢帧率</div>
        </div>
        <div class="field">
          <label style="cursor: pointer">
            <span>DMA-BUF 零拷贝通路</span>
            <input type="checkbox" v-model="cfg.vision.use_dmabuf" />
          </label>
          <div style="font-size: 11px; color: var(--text-muted)">采集 → RGA → RKNN 直通内存</div>
        </div>
        <div class="field">
          <label><span>V4L2 采集缓冲队列深度</span><strong>{{ cfg.vision.buffer_count }} 帧</strong></label>
          <input type="range" min="2" max="8" step="1" v-model.number="cfg.vision.buffer_count" />
        </div>
      </div>

      <div class="ctrl-grid">
        <div class="field">
          <label><span>网页预览分辨率</span></label>
          <select
            :value="`${cfg.preview.width}x${cfg.preview.height}`"
            @change="setPreviewResolution(($event.target as HTMLSelectElement).value)"
          >
            <option value="640x360">640×360（最省局域网流量）</option>
            <option value="960x540">960×540（均衡清晰度）</option>
            <option value="1280x720">1280×720（720p 高清预览）</option>
          </select>
        </div>
        <div class="field">
          <label><span>预览上限帧率</span><strong>{{ cfg.preview.max_fps }} FPS</strong></label>
          <input type="range" min="1" max="120" step="1" v-model.number="cfg.preview.max_fps" />
        </div>
        <div class="field">
          <label><span>MJPEG 压缩质量</span><strong>{{ cfg.preview.jpeg_quality }}</strong></label>
          <input type="range" min="35" max="95" step="1" v-model.number="cfg.preview.jpeg_quality" />
        </div>
        <div class="field">
          <label style="cursor: pointer">
            <span>无观看端自动停编预览</span>
            <input type="checkbox" v-model="cfg.preview.idle_stop_when_no_viewer" />
          </label>
          <div style="font-size: 11px; color: var(--text-muted)">关掉网页后 0 编码开销，专注推理</div>
        </div>
      </div>
    </section>
  </template>

  <!-- Tab 3: 目标跟踪 -->
  <template v-else-if="cfg.tracker">
    <section class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">多目标跟踪</h2>
        </div>
        <div class="chips">
          <button class="btn" @click="applyTrackerProfile('high_speed')">高速抗遮挡（推荐）</button>
          <button class="btn" @click="applyTrackerProfile('low_latency')">极速低延迟</button>
          <button class="btn" @click="applyTrackerProfile('balanced')">恢复默认均衡</button>
          <button class="btn primary" :disabled="saving" @click="emit('save-cfg')">保存跟踪参数</button>
        </div>
      </div>

      <div class="ctrl-grid" style="margin-bottom: 12px">
        <div class="field">
          <label style="cursor: pointer">
            <span>启用多目标跟踪与锁定</span>
            <input type="checkbox" v-model="cfg.tracker.enabled" />
          </label>
          <div style="font-size: 11px; color: var(--text-muted)">关闭后直接输出原始 YOLO 检测框（无 Track ID）</div>
        </div>
        <div class="field">
          <label style="cursor: pointer">
            <span>GMC 全局镜头晃动补偿</span>
            <input type="checkbox" v-model="cfg.tracker.gmc_enabled" />
          </label>
          <div style="font-size: 11px; color: var(--text-muted)">高速摇镜/视角突变时显著减少丢锁与串 ID</div>
        </div>
        <div class="field">
          <label><span>ByteTrack 高分阶段阈值</span><strong>{{ cfg.tracker.high_conf_threshold.toFixed(2) }}</strong></label>
          <input type="range" min="0.20" max="0.90" step="0.01" v-model.number="cfg.tracker.high_conf_threshold" />
        </div>
        <div class="field">
          <label><span>ByteTrack 低分救回阈值</span><strong>{{ cfg.tracker.low_conf_threshold.toFixed(2) }}</strong></label>
          <input type="range" min="0.05" max="0.45" step="0.01" v-model.number="cfg.tracker.low_conf_threshold" />
        </div>
      </div>

      <div class="ctrl-grid">
        <div class="field">
          <label><span>32 维 HSV 外观特征权重</span><strong>{{ cfg.tracker.appearance_weight.toFixed(2) }}</strong></label>
          <input type="range" min="0.00" max="0.80" step="0.02" v-model.number="cfg.tracker.appearance_weight" />
          <div style="font-size: 11px; color: var(--text-muted)">越高越抗同类交叉串 ID；极暗/纯黑白场景可调低</div>
        </div>
        <div class="field">
          <label><span>遮挡最大惯性外推帧数</span><strong>{{ cfg.tracker.max_coast_frames }} 帧</strong></label>
          <input type="range" min="1" max="60" step="1" v-model.number="cfg.tracker.max_coast_frames" />
          <div style="font-size: 11px; color: var(--text-muted)">目标完全被遮挡后保持锁定的最长帧数</div>
        </div>
        <div class="field">
          <label><span>外推每帧速度衰减系数</span><strong>{{ cfg.tracker.coast_velocity_decay.toFixed(2) }}</strong></label>
          <input type="range" min="0.80" max="1.00" step="0.01" v-model.number="cfg.tracker.coast_velocity_decay" />
          <div style="font-size: 11px; color: var(--text-muted)">防止长遮挡预测框飞出画面</div>
        </div>
        <div class="field">
          <label><span>遮挡重现重捕最小 IoU</span><strong>{{ cfg.tracker.reacquire_iou_min.toFixed(2) }}</strong></label>
          <input type="range" min="0.05" max="0.60" step="0.01" v-model.number="cfg.tracker.reacquire_iou_min" />
          <div style="font-size: 11px; color: var(--text-muted)">高速目标可适当降低以便遮挡后快速重捕</div>
        </div>
      </div>
    </section>
  </template>
</template>
