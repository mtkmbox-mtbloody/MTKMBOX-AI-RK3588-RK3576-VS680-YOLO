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
import { computed, ref } from 'vue'
import { api } from '../api'
import ModelDownload from './ModelDownload.vue'
import type {
  BoardCapabilities,
  CalibrationUploadResult,
  ConvertJob,
  ConvertUploadParams,
  ModelItem,
  ModelRuntimeSnapshot,
  ModelSwitchTarget,
  StaticTestImageResult,
  YoloArch,
} from '../types'
import { buildModelSwitchPayload, isModelVersionActive, resolveActiveModel } from '../utils/modelSwitch'

const props = defineProps<{
  models: ModelItem[]
  activeModelId: string
  activeModel?: ModelItem | null
  activeModelSha256?: string
  activeModelManifestSha256?: string
  runtimeModel?: ModelRuntimeSnapshot | null
  capabilities?: BoardCapabilities
  jobs: ConvertJob[]
  convertRunning: boolean
  uploading: boolean
  calUploading?: boolean
  calResult?: CalibrationUploadResult | null
  testImgBusy?: boolean
  testImgResult?: StaticTestImageResult | null
  enabledClassIds?: number[]
}>()

const emit = defineEmits<{
  (e: 'switch-model', target: ModelSwitchTarget): void
  (e: 'delete-model', id: string): void
  (e: 'validate-manifest', jsonText: string): void
  (e: 'convert-upload', params: ConvertUploadParams): void
  (e: 'download-official'): void
  (e: 'upload-calibration', file: File, label: string): void
  (e: 'run-test-image', file: File): void
  (e: 'refresh-jobs'): void
  (e: 'update-enabled-classes', ids: number[]): void
}>()

const activeVer = computed(() => ({
  id: props.activeModelId,
  sha256: props.activeModelSha256 || props.activeModel?.sha256 || '',
  manifest_sha256: props.activeModelManifestSha256 || props.activeModel?.manifest_sha256 || '',
}))

const confirmedActiveModel = computed(() =>
  resolveActiveModel(props.models, props.activeModel, activeVer.value),
)

function isRowActive(m: ModelItem): boolean {
  return isModelVersionActive(m, activeVer.value)
}

function shortDigest(hex?: string): string {
  const s = (hex || '').trim()
  return s.length > 12 ? s.slice(0, 12) : s || '--'
}

interface ArchOption {
  value: YoloArch
  label: string
  tier: 'recommended' | 'compatible' | 'caution'
  tierLabel: string
  hint: string
}

const archOptions: ArchOption[] = [
  {
    value: 'yolo26',
    label: 'YOLO26（去 DFL 极速）',
    tier: 'recommended',
    tierLabel: 'RK3588 首推',
    hint: '原生去 DFL 直接 4 通道回归，后处理零 Softmax；建议保持关闭 end2end 以避免旧版 rknn-toolkit2 Top-K 算子回落 CPU。',
  },
  {
    value: 'yolov8',
    label: 'YOLOv8（经典稳定）',
    tier: 'recommended',
    tierLabel: 'RK3588 推荐',
    hint: 'Rockchip 生态最成熟，已内置原生 INT8 阈值剪枝与 3 分支 DFL 零拷贝路径，INT8 量化掉点小。',
  },
  {
    value: 'yolov5',
    label: 'YOLOv5（工业锚框版）',
    tier: 'compatible',
    tierLabel: '全功能兼容',
    hint: '支持 rknn_model_zoo 3 分支 Anchor 与标准扁平 obj*cls 输出，适合存量工业客户权重直接迁移。',
  },
  {
    value: 'yolov6',
    label: 'YOLOv6（RepVGG 骨架）',
    tier: 'compatible',
    tierLabel: '全功能兼容',
    hint: 'RepVGG 重参数化结构对 NPU 友好，支持直接回归与扁平检测头。',
  },
  {
    value: 'yolov7',
    label: 'YOLOv7（E-ELAN 锚框版）',
    tier: 'compatible',
    tierLabel: '全功能兼容',
    hint: '支持 3 分支 Anchor 与扁平 obj*cls 解码；建议导出推理模式（reparameterized）权重。',
  },
  {
    value: 'yolov9',
    label: 'YOLOv9（GELAN）',
    tier: 'compatible',
    tierLabel: '全功能兼容',
    hint: '精度高；导出 ONNX 时请移除辅助训练分支（仅保留主检测头），否则多分支张量数会不匹配。',
  },
  {
    value: 'yolo11',
    label: 'YOLO11（Ultralytics）',
    tier: 'compatible',
    tierLabel: '全功能兼容',
    hint: '完全兼容 YOLOv8 DFL 与扁平输出；受 C2PSA 模块影响，同等尺寸下 RK3588 延迟通常略高于 YOLOv8n。',
  },
  {
    value: 'yolox',
    label: 'YOLOX（无锚框解耦头）',
    tier: 'compatible',
    tierLabel: '全功能兼容',
    hint: '使用 [cx,cy,w,h,obj,cls...] 扁平 obj*cls 解码器，支持常见 640/416 导出模型。',
  },
  {
    value: 'yolov10',
    label: 'YOLOv10（NMS-Free）',
    tier: 'caution',
    tierLabel: '需实板测速',
    hint: '支持扁平与 end2end 端到端 [N,6] 解码；内置 Top-K 算子在 RK3588 NPU 上可能回落 CPU 导致延迟上升。',
  },
  {
    value: 'yolo12',
    label: 'YOLO12（Area Attention）',
    tier: 'caution',
    tierLabel: '需实板测速',
    hint: '兼容解码器可导入运行，但 Area Attention 在 RK3588 NPU 上吞吐通常明显低于 YOLO26/YOLOv8，高速实时跟踪需实板核验。',
  },
]

const layoutOptions = [
  { value: 'auto', label: 'auto（按架构/ONNX 自动识别）' },
  { value: 'yolo26_direct_3branch', label: 'yolo26_direct_3branch（YOLO26/v6 3分支直接回归）' },
  { value: 'yolo26_direct_3branch_score_sum', label: 'yolo26_direct_3branch_score_sum（含 score_sum）' },
  { value: 'yolo26_end2end_xyxy', label: 'yolo26_end2end_xyxy（YOLO26/v10 端到端 [N,6]）' },
  { value: 'yolov8_dfl_3branch', label: 'yolov8_dfl_3branch（v8/v9/11/12 3分支 DFL）' },
  { value: 'yolov8_dfl_3branch_score_sum', label: 'yolov8_dfl_3branch_score_sum（含 score_sum）' },
  { value: 'yolov8_xywh_cls_flat', label: 'yolov8_xywh_cls_flat（Ultralytics 标准扁平头）' },
  { value: 'yolov5_anchor_3branch', label: 'yolov5_anchor_3branch（v5/v7 3分支 Anchor）' },
  { value: 'yolov5_xywh_obj_cls_flat', label: 'yolov5_xywh_obj_cls_flat（v5/v7/YOLOX 扁平 obj*cls）' },
]

const selectedFile = ref<File | null>(null)
const fileInputRef = ref<HTMLInputElement | null>(null)
const arch = ref<YoloArch>('yolo26')
const precision = ref<'fp16' | 'int8'>('int8')
const defaultInputSize = 320
const inputSize = ref(defaultInputSize)
const fixedInputSize = ref(false)
const colorOrder = ref<'RGB' | 'BGR'>('RGB')
const layout = ref<string>('auto')
const modelId = ref('')
const modelName = ref('')
const classesText = ref('')
const end2end = ref(false)
const calibrationDir = ref('')
const calibrationLabel = ref('')
const manifestText = ref('')

const inspectBusy = ref(false)
let inspectSeq = 0
const rknnCount = ref(0)
const inspectNote = ref('')
const inspectedClasses = ref<string[]>([])
const activeClassQuery = ref('')
const uploadClassQuery = ref('')

const COCO80_PRESET =
  'person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush'

const parsedUploadClasses = computed(() => {
  const raw = classesText.value.trim()
  if (raw) {
    return raw
      .split(/[\n,]+/)
      .map((s) => s.trim())
      .filter(Boolean)
  }
  return inspectedClasses.value
})

const filteredUploadClasses = computed(() => {
  const q = uploadClassQuery.value.trim().toLowerCase()
  return parsedUploadClasses.value
    .map((name, idx) => ({ idx, name }))
    .filter((item) => !q || item.name.toLowerCase().includes(q) || String(item.idx) === q)
})

const filteredActiveModelClasses = computed(() => {
  const list = confirmedActiveModel.value?.classes ?? []
  const q = activeClassQuery.value.trim().toLowerCase()
  return list
    .map((name, idx) => ({ idx, name }))
    .filter((item) => !q || item.name.toLowerCase().includes(q) || String(item.idx) === q)
})

function toggleActiveModelClass(cid: number) {
  const cur = new Set(props.enabledClassIds ?? [])
  if (cur.has(cid)) {
    cur.delete(cid)
  } else {
    cur.add(cid)
  }
  emit('update-enabled-classes', Array.from(cur).sort((a, b) => a - b))
}

async function inspectSelectedModel(f: File) {
  const seq = ++inspectSeq
  inspectBusy.value = true
  inspectNote.value = '正在读取模型内置类别与尺寸...'
  inspectedClasses.value = []
  try {
    const res = await api.inspectModel(f, arch.value)
    if (seq !== inspectSeq || selectedFile.value !== f) return
    if (res.source === 'rknn_graph') {
      rknnCount.value = res.num_classes
      if (res.arch) arch.value = res.arch
      if (res.precision) precision.value = res.precision
      if (res.output_layout) layout.value = res.output_layout
      end2end.value = false
    }
    if (res.input_size && res.input_size >= 160 && res.input_size <= 1280 && res.input_size % 32 === 0) {
      inputSize.value = res.input_size
      fixedInputSize.value = selectedExt.value === '.onnx' || selectedExt.value === '.rknn'
    }
    if (res.classes && res.classes.length > 0) {
      inspectedClasses.value = res.classes
      classesText.value = res.classes.join(',')
    } else {
      classesText.value = ''
    }
    inspectNote.value = res.note || (res.classes?.length ? `已自动识别 ${res.classes.length} 个类别` : '留空将由板端自动识别')
  } catch (e) {
    if (seq !== inspectSeq || selectedFile.value !== f) return
    inspectNote.value = e instanceof Error ? `自动识别提示：${e.message}` : '暂无法在线预览类别，上传时板端仍会自动识别'
  } finally {
    if (seq === inspectSeq) inspectBusy.value = false
  }
}

const currentArchMeta = computed(
  () => archOptions.find((a) => a.value === arch.value) ?? archOptions[0],
)

const selectedExt = computed(() => {
  const n = selectedFile.value?.name.toLowerCase() ?? ''
  if (n.endsWith('.rknn')) return '.rknn'
  if (n.endsWith('.onnx')) return '.onnx'
  if (n.endsWith('.pt')) return '.pt'
  return ''
})

const needsCalibrationHint = computed(
  () => precision.value === 'int8' && (selectedExt.value === '.onnx' || selectedExt.value === '.pt'),
)

function inferArchFromFilename(name: string): YoloArch | null {
  const low = name.toLowerCase()
  if (low.includes('yolo26') || low.includes('yolov26')) return 'yolo26'
  if (low.includes('yolo12') || low.includes('yolov12')) return 'yolo12'
  if (low.includes('yolo11') || low.includes('yolov11')) return 'yolo11'
  if (low.includes('yolov10') || low.includes('yolo10')) return 'yolov10'
  if (low.includes('yolov9') || low.includes('yolo9')) return 'yolov9'
  if (low.includes('yolov8') || low.includes('yolo8')) return 'yolov8'
  if (low.includes('yolov7') || low.includes('yolo7')) return 'yolov7'
  if (low.includes('yolov6') || low.includes('yolo6')) return 'yolov6'
  if (low.includes('yolov5') || low.includes('yolo5')) return 'yolov5'
  if (low.includes('yolox')) return 'yolox'
  return null
}

function onPickModelFile(ev: Event) {
  const input = ev.target as HTMLInputElement
  const f = input.files?.[0] ?? null
  inspectSeq++
  inspectBusy.value = false
  rknnCount.value = 0
  classesText.value = ''
  layout.value = 'auto'
  end2end.value = false
  if (selectedFile.value) inputSize.value = defaultInputSize
  fixedInputSize.value = false
  selectedFile.value = f
  if (f) {
    const inferred = inferArchFromFilename(f.name)
    if (inferred) arch.value = inferred
    void inspectSelectedModel(f)
  } else {
    inspectedClasses.value = []
    inspectNote.value = ''
  }
}

const countMismatch = computed(() => rknnCount.value > 0 && parsedUploadClasses.value.length !== rknnCount.value)

function submitConvertUpload() {
  if (!selectedFile.value || inspectBusy.value || countMismatch.value || props.convertRunning || props.uploading) return
  emit('convert-upload', {
    file: selectedFile.value,
    id: modelId.value.trim() || undefined,
    name: modelName.value.trim() || undefined,
    arch: arch.value,
    precision: precision.value,
    size: inputSize.value,
    color_order: colorOrder.value,
    layout: layout.value,
    classes: classesText.value.trim(),
    end2end: end2end.value,
    calibration_dir: calibrationDir.value.trim() || undefined,
    calibration_label: calibrationLabel.value.trim() || undefined,
  })
  selectedFile.value = null
  inputSize.value = defaultInputSize
  fixedInputSize.value = false
  rknnCount.value = 0
  inspectedClasses.value = []
  inspectNote.value = ''
  if (fileInputRef.value) fileInputRef.value.value = ''
}

async function onPickManifestFile(ev: Event) {
  const input = ev.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  manifestText.value = await file.text()
  input.value = ''
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / (1024 * 1024)).toFixed(2)} MB`
}

function onPickCalibrationZip(ev: Event) {
  const input = ev.target as HTMLInputElement
  const f = input.files?.[0]
  if (!f) return
  emit('upload-calibration', f, calibrationLabel.value.trim())
  input.value = ''
}

function onPickTestImage(ev: Event) {
  const input = ev.target as HTMLInputElement
  const f = input.files?.[0]
  if (!f) return
  emit('run-test-image', f)
  input.value = ''
}

function applyUploadedCalibration() {
  if (!props.calResult) return
  calibrationDir.value = props.calResult.calibration_dir
  calibrationLabel.value = props.calResult.calibration_label
}
const sections = ['我的模型', '导入模型', '验证']
const section = ref(0)
const demoId = 'ultralytics-yolov8n-320-int8'
const demoModel = computed(() => props.models.find(m => m.id === demoId))
const demoJob = computed(() => props.jobs.find(job => job.model_id === demoId))
</script>

<template>
  <div class="tabs" role="group" aria-label="切换内容">
    <button v-for="(label,i) in sections" :key="label" class="tab-btn" :class="{active: section === i}" :aria-pressed="section === i" @click="section=i">{{label}}</button>
  </div>
  <section v-if="section !== 2" class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">YOLOv8n · 默认通用模型（按需下载）</h2>
        <div class="demo-info">固定 320×320 · INT8 · COCO 80 类，含人物（person，类别 0）和小车（car，类别 2）</div>
      </div>
      <template v-if="demoModel">
        <a v-if="isRowActive(demoModel)" class="btn primary" href="./track.html" target="_blank" rel="noopener">打开 3D 小车测试 ↗</a>
        <a v-if="isRowActive(demoModel)" class="btn" href="./track.html?scene=people" target="_blank" rel="noopener">打开 3D 人物跟拍测试 ↗</a>
        <button v-else class="btn primary" :disabled="convertRunning || uploading"
          @click="emit('switch-model', buildModelSwitchPayload(demoModel))">试跑并切换</button>
      </template>
      <button v-else class="btn primary" :disabled="uploading || convertRunning || demoJob?.status === 'running'"
        @click="emit('download-official')">
        {{ demoJob?.status === 'running' ? '处理中…' : demoJob?.status === 'failed' ? '重新下载并转换' : '一键下载并转换' }}
      </button>
    </div>
    <div class="model-guide">
      想针对自己的场景优化精度和速度，可在「导入模型」中使用自定义模型。
      优先试 <strong>320×320</strong>，兼顾精度和速度。更看重速度可试 <strong>160×160</strong>，但可能漏检小目标。
    </div>
    <div v-if="demoModel" class="demo-info">
      {{ isRowActive(demoModel) ? '请在 HDMI 源电脑上打开测试页。人物跟拍沿用当前检测设置，请先在检测页选中人物。' : '已加入模型库。试跑通过后才会切换当前模型。' }}
    </div>
    <template v-else>
      <ModelDownload v-if="demoJob && (demoJob.status === 'running' || demoJob.download)" :job="demoJob" />
      <div v-if="demoJob?.status === 'failed'" role="alert" class="demo-info">{{ demoJob.message }}</div>
      <div class="demo-info">
        盒子仅从第三方镜像 gh-proxy.com 下载 Ultralytics 权重和 COCO128 校准图片（约 13.53 MB），不直连 GitHub。两份文件均通过 SHA-256 校验后才会转换。预计时间仅含下载。
        转换时会暂停检测，不采集或上传画面，完成后保留当前模型。
        <a href="https://www.ultralytics.com/license" target="_blank" rel="noopener noreferrer">查看模型许可 ↗</a>
      </div>
    </template>
  </section>
  <section v-show="section === 1" class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">导入与转换</h2>
      </div>
      <span class="chip" :class="convertRunning ? 'warn' : 'ok'">
        {{ convertRunning ? '后台转换中（单任务排队）' : '空闲 · 可提交转换' }}
      </span>
    </div>

    <div class="form-grid" style="margin-bottom: 12px">
      <div class="field">
        <label>选择模型权重文件（.rknn / .onnx / .pt）</label>
        <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap">
          <label class="btn" style="cursor: pointer">
            选择模型文件
            <input
              ref="fileInputRef"
              type="file"
              accept=".rknn,.onnx,.pt"
              style="display: none"
              @change="onPickModelFile"
            />
          </label>
          <span v-if="selectedFile" class="chip ok">
            {{ selectedFile.name }}（{{ formatBytes(selectedFile.size) }}）
          </span>
          <span v-else style="font-size: 12px; color: var(--text-muted)">
            直接导入 .rknn，或在设备上转换 .onnx 和 .pt。仅选择来源可信的文件，加载 .pt 可能执行其中的代码。
          </span>
        </div>
      </div>

      <div class="field">
        <label>YOLO 架构版本（支持全系列客户模型）</label>
        <select v-model="arch">
          <option v-for="opt in archOptions" :key="opt.value" :value="opt.value">
            {{ opt.label }} · [{{ opt.tierLabel }}]
          </option>
        </select>
      </div>

      <div class="field">
        <label>{{ selectedExt === '.rknn' ? '已编译模型精度' : '编译精度' }}</label>
        <select v-model="precision" :disabled="rknnCount > 0">
          <option value="int8">INT8</option>
          <option value="fp16">FP16</option>
        </select>
      </div>

      <div class="field">
        <label>模型输入边长（32 的倍数）</label>
        <select v-model.number="inputSize" :disabled="inspectBusy || fixedInputSize || rknnCount > 0">
          <option v-if="![160,320,416,512,640,736,800,960,1280].includes(inputSize)" :value="inputSize">{{ inputSize }}×{{ inputSize }}</option>
          <option :value="320">320×320（推荐 · 均衡）</option>
          <option :value="160">160×160（速度优先）</option>
          <option :value="416">416×416</option>
          <option :value="512">512×512（速度与小目标均衡）</option>
          <option :value="640">640×640（标准高精度）</option>
          <option :value="736">736×736</option>
          <option :value="800">800×800</option>
          <option :value="960">960×960</option>
          <option :value="1280">1280×1280（超小目标）</option>
        </select>
        <div class="demo-info">静态 ONNX 和已编译的 RKNN 需匹配原始输入尺寸。要更改尺寸，请从源模型重新导出。</div>
      </div>

      <div class="field">
        <label>输出张量布局</label>
        <select v-model="layout">
          <option v-for="l in layoutOptions" :key="l.value" :value="l.value">{{ l.label }}</option>
        </select>
      </div>

      <div class="field">
        <label>输入通道顺序</label>
        <select v-model="colorOrder">
          <option value="RGB">RGB（Ultralytics / YOLOv5~26 默认）</option>
          <option value="BGR">BGR（部分 YOLOX / OpenCV 导出）</option>
        </select>
      </div>

      <div class="field" style="grid-column: 1 / -1">
        <label style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px">
          <span>
            类别表（自动从模型识别 · 无需手填，也可改名或用快捷预设）
            <strong v-if="parsedUploadClasses.length > 0" style="margin-left: 6px; color: var(--ok)">
              已识别 {{ parsedUploadClasses.length }} 类
            </strong>
          </span>
          <span style="display: flex; gap: 6px; flex-wrap: wrap">
            <button
              v-if="selectedFile"
              type="button"
              class="btn"
              style="padding: 2px 8px; font-size: 11px"
              :disabled="inspectBusy"
              @click="inspectSelectedModel(selectedFile)"
            >
              {{ inspectBusy ? '识别中…' : '重新识别文件类别' }}
            </button>
            <button type="button" class="btn" style="padding: 2px 8px; font-size: 11px" @click="classesText = ''">
              留空自动识别
            </button>
            <button type="button" class="btn" style="padding: 2px 8px; font-size: 11px" @click="classesText = COCO80_PRESET">
              COCO 80类
            </button>
            <button type="button" class="btn" style="padding: 2px 8px; font-size: 11px" @click="classesText = 'target'">
              单目标
            </button>
          </span>
        </label>
        <input
          v-model="classesText"
          placeholder="留空 = 自动识别（.pt 自动读内置标签，.onnx 自动读元数据/输出维度）；如需改名可逗号分隔覆盖"
        />
        <div v-if="countMismatch" role="alert">该模型需要 {{ rknnCount }} 个类别，请按训练顺序填写。</div>
        <div v-if="inspectNote" style="font-size: 11px; color: var(--ok); margin-top: 4px">
          {{ inspectNote }}
        </div>
        <div v-if="parsedUploadClasses.length > 0" style="margin-top: 8px; padding: 8px; border-radius: 8px; background: var(--bg); border: 1px solid var(--border)">
          <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap">
            <span style="font-size: 11px; color: var(--text-muted)">
              模型包含的完整类别列表（解码顺序固定为 0..{{ parsedUploadClasses.length - 1 }}，切换生效后可在模型列表选择检测类别）：
            </span>
            <input
              v-if="parsedUploadClasses.length > 12"
              v-model="uploadClassQuery"
              type="text"
              placeholder="筛选查看类别..."
              style="padding: 3px 8px; font-size: 11px; max-width: 150px"
            />
          </div>
          <div class="chips" style="max-height: 110px; overflow-y: auto">
            <span v-for="item in filteredUploadClasses" :key="`${item.idx}-${item.name}`" class="chip">
              {{ item.idx }}: {{ item.name }}
            </span>
          </div>
        </div>
      </div>

      <div class="field">
        <label>可选：自定义模型 ID / 展示名</label>
        <div style="display: flex; gap: 6px">
          <input v-model="modelId" placeholder="留空自动生成 ID" />
          <input v-model="modelName" placeholder="展示名称" />
        </div>
      </div>

      <div v-if="needsCalibrationHint" class="field">
        <label>板端 INT8 校准图（留空自动抓取当前 HDMI 画面校准，也可上传自定义 .zip）</label>
        <div style="display: flex; gap: 6px; flex-wrap: wrap; align-items: center">
          <input v-model="calibrationDir" placeholder="留空 = 自动采集当前 HDMI IN 画面（或填目录）" style="flex: 1; min-width: 180px" />
          <label class="btn" style="cursor: pointer">
            {{ calUploading ? '解压中…' : '上传校准图 (.zip)' }}
            <input type="file" accept=".zip,application/zip" style="display: none" :disabled="calUploading" @change="onPickCalibrationZip" />
          </label>
          <button v-if="calResult" type="button" class="btn primary" @click="applyUploadedCalibration">
            填入刚上传 ({{ calResult.image_count }} 张)
          </button>
        </div>
        <div v-if="calResult" style="font-size: 11px; color: var(--ok); margin-top: 4px">
          已解压 {{ calResult.image_count }} 张校准图至 <code>{{ calResult.calibration_dir }}</code>
        </div>
      </div>

      <div v-if="needsCalibrationHint" class="field">
        <label>INT8 校准集说明标签</label>
        <input v-model="calibrationLabel" placeholder="例如 scene_indoor_100imgs" />
      </div>
    </div>

    <div
      style="
        padding: 10px 12px;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: var(--card-2);
        font-size: 12px;
        color: var(--text-muted);
        margin-bottom: 12px;
        display: flex;
        flex-direction: column;
        gap: 6px;
      "
    >
      <div>
        <strong style="color: var(--text)">{{ currentArchMeta.label }}</strong>
        <span class="chip" :class="currentArchMeta.tier === 'recommended' ? 'ok' : currentArchMeta.tier === 'caution' ? 'warn' : ''" style="margin-left: 8px">
          {{ currentArchMeta.tierLabel }}
        </span>
        <div style="margin-top: 4px">{{ currentArchMeta.hint }}</div>
      </div>

      <div v-if="selectedExt === '.rknn'">RKNN 已编译，直接校验入库，无需转换或校准。请核对类别顺序。</div>
      <div v-if="selectedExt === '.pt'" style="color: var(--warn)">
        提示：香橙派 5 Plus <strong>4GB 机型</strong>已支持常规 <code>n/s/m</code> 级 <code>.pt</code>（≤60 MB）直接上传转换并自动读取类别表；超大 <code>l/x</code> 模型仍建议先在电脑导出静态 <code>.onnx</code> 或直接上传 <code>.rknn</code>。
      </div>
      <div v-if="needsCalibrationHint" style="color: var(--ok)">
        <strong>INT8</strong> 量化需要校准图片。若未上传校准图 <code>.zip</code>，系统将自动抓取当前 HDMI IN 实时画面用于量化校准（未接 HDMI 时可切选 <strong>FP16</strong> 免校准）。
      </div>
      <label
        v-if="selectedExt !== '.rknn' && (arch === 'yolo26' || arch === 'yolov10')"
        style="display: flex; align-items: center; gap: 6px; color: var(--text); cursor: pointer"
      >
        <input v-model="end2end" type="checkbox" />
        启用 end2end NMS-Free 输出（RK3588 默认关闭以防旧版 rknn-toolkit2 Top-K 算子不兼容）
      </label>
    </div>

    <div style="display: flex; gap: 8px; align-items: center; flex-wrap: wrap">
      <button
        class="btn primary"
        :disabled="!selectedFile || inspectBusy || countMismatch || convertRunning || uploading"
        @click="submitConvertUpload"
      >
        {{ uploading ? '正在上传...' : selectedExt === '.rknn' ? '上传并校验入库 (.rknn)' : '上传并在后台转为 RKNN' }}
      </button>
      <button class="btn" @click="emit('refresh-jobs')">刷新转换任务</button>
    </div>
  </section>

  <section v-show="section === 1" v-if="jobs.length > 0" class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">最近模型转换任务（{{ jobs.length }}）</h2>
      </div>
      <button class="btn" @click="emit('refresh-jobs')">刷新状态</button>
    </div>

    <div style="display: flex; flex-direction: column; gap: 10px">
      <div
        v-for="job in jobs"
        :key="job.job_id"
        style="border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; background: var(--card-2)"
      >
        <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap">
          <div>
            <strong>{{ job.model_id }}</strong>
            <span style="font-size: 12px; color: var(--text-muted); margin-left: 8px">
              {{ job.filename }} · {{ job.arch.toUpperCase() }} · {{ job.precision.toUpperCase() }} · {{ job.size }}×{{ job.size }}
            </span>
          </div>
          <div class="chips">
            <span v-if="job.simulated" class="chip warn">离线仿真验证</span>
            <span
              class="chip"
              :class="job.status === 'succeeded' ? 'ok' : job.status === 'failed' ? 'danger' : 'warn'"
            >
              {{ job.status === 'running' ? (job.stage === 'download' ? '下载中' : job.stage === 'unpack' ? '解压中' : `转换中 ${job.progress}%`) : job.status === 'succeeded' ? '已完成并入库' : job.download ? '下载失败' : '转换失败' }}
            </span>
          </div>
        </div>
        <ModelDownload v-if="job.download" :job="job" />
        <div v-else-if="job.stage !== 'unpack'"
          style="
            margin: 8px 0;
            height: 6px;
            background: var(--border);
            border-radius: 999px;
            overflow: hidden;
          "
        >
          <div
            :style="{
              width: `${Math.min(100, Math.max(0, job.progress))}%`,
              height: '100%',
              background: job.status === 'failed' ? 'var(--danger)' : 'var(--accent)',
              transition: 'width 0.25s ease',
            }"
          />
        </div>
        <div v-if="!job.download || job.status === 'failed'" style="font-size: 12px; color: var(--text)">{{ job.message }}</div>
        <details v-if="job.logs?.length" style="margin-top: 6px">
          <summary style="font-size: 11px; color: var(--text-muted); cursor: pointer">
            查看转换日志（{{ job.logs.length }} 行）
          </summary>
          <pre
            style="
              margin: 6px 0 0;
              padding: 8px;
              border-radius: 6px;
              background: var(--bg);
              font-size: 11px;
              max-height: 160px;
              overflow: auto;
              white-space: pre-wrap;
            "
          >{{ job.logs.join('\n') }}</pre>
        </details>
      </div>
    </div>
  </section>

  <section v-show="section === 0" class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">已安装模型</h2>
      </div>
      <span class="chip">切换失败自动保留上一个有效模型</span>
    </div>

    <div
      style="
        margin-bottom: 12px;
        padding: 10px 12px;
        border-radius: 8px;
        border: 1px solid var(--border);
        background: var(--card-2);
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
        flex-wrap: wrap;
      "
    >
      <div>
        <div style="font-size: 11px; color: var(--text-muted); margin-bottom: 4px">当前已确认生效模型</div>
        <template v-if="confirmedActiveModel">
          <div style="font-size: 13px">
            <strong>{{ confirmedActiveModel.name }}</strong>
            <span class="chip ok" style="margin-left: 6px">{{ confirmedActiveModel.id }}</span>
            <span class="chip" style="margin-left: 6px">
              {{ confirmedActiveModel.input.width }}×{{ confirmedActiveModel.input.height }} {{ confirmedActiveModel.input.color_order }}
            </span>
          </div>
          <div style="font-size: 11px; color: var(--text-muted); margin-top: 4px">
            权重 <code>{{ shortDigest(confirmedActiveModel.sha256) }}</code> · 清单 <code>{{ shortDigest(confirmedActiveModel.manifest_sha256) }}</code> · 共 {{ confirmedActiveModel.classes.length }} 类
          </div>
          <div
            v-if="confirmedActiveModel.classes.length > 0"
            style="margin-top: 8px; padding: 8px; border-radius: 8px; background: var(--bg); border: 1px solid var(--border)"
          >
            <div style="display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: wrap">
              <span style="font-size: 11px; color: var(--text-muted)">
                自选当前模型要检测的类别（点击即生效，不选默认检测全部 {{ confirmedActiveModel.classes.length }} 类
                <template v-if="(enabledClassIds?.length ?? 0) > 0">
                  · 已勾选 <strong style="color: var(--accent)">{{ enabledClassIds?.length }}</strong> 类
                </template>
                ）：
              </span>
              <input
                v-if="confirmedActiveModel.classes.length > 12"
                v-model="activeClassQuery"
                type="text"
                placeholder="搜索类别名或编号..."
                style="padding: 3px 8px; font-size: 11px; max-width: 150px"
              />
            </div>
            <div class="chips" style="max-height: 130px; overflow-y: auto">
              <button
                type="button"
                class="tab-btn"
                :class="{ active: (enabledClassIds?.length ?? 0) === 0 }"
                @click="emit('update-enabled-classes', [])"
              >
                全部类别
              </button>
              <button
                v-for="item in filteredActiveModelClasses"
                :key="`${item.idx}-${item.name}`"
                type="button"
                class="tab-btn"
                :class="{ active: (enabledClassIds ?? []).includes(item.idx) }"
                @click="toggleActiveModelClass(item.idx)"
              >
                {{ item.idx }}: {{ item.name }}
              </button>
            </div>
          </div>
        </template>
        <div v-else style="font-size: 12px; color: var(--text-muted)">
          尚未选择模型。请从下方列表切换，或先导入模型。
        </div>
      </div>
      <div v-if="runtimeModel" class="chips">
        <span class="chip" :class="runtimeModel.matches_confirmed ? 'ok' : 'warn'">
          {{
            !runtimeModel.vision_online
              ? '视觉服务离线'
              : runtimeModel.matches_confirmed
                ? '运行态与已确认版本一致'
                : `运行态待对齐 (${runtimeModel.active_model_id || '空闲'})`
          }}
        </span>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>模型 ID / 名称</th>
            <th>架构与输入</th>
            <th>量化与布局</th>
            <th>解码器 / 类别数</th>
            <th>状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="m in models" :key="`${m.id}:${m.manifest_sha256 || m.sha256}`">
            <td>
              <strong>{{ m.name }}</strong>
              <span v-if="m.id === activeModelId && !isRowActive(m)" class="chip warn" style="margin-left: 6px">同 ID 新候选（未生效）</span>
              <div style="font-size: 11px; color: var(--text-muted)">
                {{ m.id }} · {{ m.model_file }} · 权重 {{ shortDigest(m.sha256) }} / 清单 {{ shortDigest(m.manifest_sha256) }}
              </div>
            </td>
            <td>
              <span class="chip" style="margin-right: 4px">{{ m.arch.toUpperCase() }}</span>
              {{ m.input.width }}×{{ m.input.height }} · {{ m.input.color_order }}
            </td>
            <td>
              {{ m.quantization.mode }}
              <div style="font-size: 11px; color: var(--text-muted)">{{ m.output_layout }}</div>
            </td>
            <td>{{ m.decoder_version }} · {{ m.classes.length }} 类</td>
            <td>
              <span class="chip" :class="m.simulated_weights ? 'warn' : 'ok'">
                {{ m.trial_status || (m.valid ? '已校验' : '未通过') }}
              </span>
            </td>
            <td>
              <div style="display: flex; gap: 6px">
                <button
                  class="btn"
                  :class="{ primary: isRowActive(m) }"
                  :disabled="isRowActive(m)"
                  @click="emit('switch-model', buildModelSwitchPayload(m))"
                >
                  {{ isRowActive(m) ? '当前使用' : '试跑并切换' }}
                </button>
                <button
                  v-if="m.id !== activeModelId"
                  class="btn danger"
                  @click="emit('delete-model', m.id)"
                >
                  移除
                </button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>

  <!-- 免接 HDMI 静态单图模型测试 -->
  <section v-show="section === 2" class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">
          {{
            capabilities && !capabilities.static_test_image_inference
              ? '静态测试图元数据核对（板端单图 NPU 推理暂未接入）'
              : '单张静态测试图验证（不接 HDMI 即可核对色序、ROI 与模型输入布局）'
          }}
        </h2>
      </div>
      <div class="chips">
        <span v-if="capabilities && !capabilities.static_test_image_inference" class="chip warn">仅元数据核对</span>
        <label class="btn primary" style="cursor: pointer">
          {{ testImgBusy ? '验证中…' : '上传测试图 (.jpg / .png)' }}
          <input type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png" style="display: none" :disabled="testImgBusy" @change="onPickTestImage" />
        </label>
      </div>
    </div>

    <div
      v-if="capabilities && !capabilities.static_test_image_inference"
      style="margin-bottom: 10px; padding: 8px 10px; border-radius: 8px; font-size: 12px; color: var(--warn); background: rgba(245, 158, 11, 0.12)"
    >
      {{ capabilities.static_test_image_reason || '板端尚未接入单图离线 RKNN 推理通道，当前上传仅做图片格式与模型元数据核对，不会返回 NPU 检出框。' }}
    </div>

    <div v-if="!testImgResult" style="font-size: 12px; color: var(--text-muted)">
      支持上传任意一张场景截图（≤ 16 MB），核对当前激活模型（<strong>{{ activeModelId || '未选择' }}</strong>）的输入尺寸、RGB/BGR 色序、ROI 区域与 Letterbox 映射；若模型识别异常，先用单图复测即可快速定位问题。
    </div>
    <div v-else style="display: grid; grid-template-columns: minmax(220px, 340px) 1fr; gap: 12px; align-items: start">
      <div v-if="testImgResult.preview_data_url" style="border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: #0b0c0f">
        <img :src="testImgResult.preview_data_url" alt="静态图测试结果" style="width: 100%; display: block" />
      </div>
      <div style="display: flex; flex-direction: column; gap: 8px">
        <div class="chips">
          <span class="chip ok">{{ testImgResult.image_width }}×{{ testImgResult.image_height }} ({{ testImgResult.image_format.toUpperCase() }})</span>
          <span class="chip">{{ testImgResult.model.active_model_id }}</span>
          <span v-if="testImgResult.model.input" class="chip">{{ testImgResult.model.input }}</span>
          <span v-if="testImgResult.simulated" class="chip warn">开发机模拟叠加框</span>
        </div>
        <div style="font-size: 12px; color: var(--text-muted)">
          布局：<code>{{ testImgResult.model.output_layout || '--' }}</code> · 解码器：<code>{{ testImgResult.model.decoder_version || '--' }}</code> · 检出框数：<strong>{{ testImgResult.boxes.length }}</strong>
        </div>
        <div style="font-size: 12px; color: var(--text)">{{ testImgResult.note }}</div>
      </div>
    </div>
  </section>

  <section v-show="section === 2" class="card">
    <div class="card-head">
      <div>
        <h2 class="card-title">模型清单校验</h2>
      </div>
      <div class="chips">
        <label class="btn" style="cursor: pointer">
          选择 JSON 文件
          <input type="file" accept=".json,application/json" style="display: none" @change="onPickManifestFile" />
        </label>
        <button class="btn primary" :disabled="!manifestText.trim()" @click="emit('validate-manifest', manifestText)">
          校验并登记清单
        </button>
      </div>
    </div>
    <div class="field">
      <textarea
        v-model="manifestText"
        rows="7"
        placeholder='{"schema_version":"1.0","id":"...","arch":"yolo26","target_platform":"rk3588","output_layout":"yolo26_direct_3branch","decoder_version":"yolo26_direct_v1",...}'
      />
      <div style="font-size: 11px; color: var(--text-muted)">
        支持全系列 10 种 YOLO 架构（YOLOv5/v6/v7/v8/v9/v10/11/12/26/YOLOX）及 5 套通用解码器；板端部署会对 `.rknn` 权重执行流式 SHA256 核对。
      </div>
    </div>
  </section>
</template>

<style scoped>
.model-guide { margin-bottom: 10px; line-height: 1.6; }
.demo-info { color: var(--text-muted); font-size: 13px; line-height: 1.6; overflow-wrap: anywhere; }
.demo-info a { color: inherit; text-decoration: underline; }
.demo-info[role="alert"] { color: var(--danger, #e05252); margin-bottom: 6px; }
</style>
