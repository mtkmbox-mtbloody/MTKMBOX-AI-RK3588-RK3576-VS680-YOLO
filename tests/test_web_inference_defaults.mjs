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

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../web/', import.meta.url))
const require = createRequire(new URL('../web/package.json', import.meta.url))
const { h, reactive } = require('vue')
const { renderToString } = require('vue/server-renderer')
const { createServer } = await import('../web/node_modules/vite/dist/node/index.js')
const vite = await createServer({ root, optimizeDeps: { noDiscovery: true, include: [] }, server: { middlewareMode: true, hmr: false, watch: null } })
try {
  const { default: DetectionView } = await vite.ssrLoadModule('/src/components/DetectionView.vue')
  const cfg = reactive(JSON.parse(readFileSync(new URL('../deploy/config/default.json', import.meta.url), 'utf8')))
  const initialPreview = cfg.preview.max_fps
  const render = (configure, status = null) => renderToString(h({
    ...DetectionView,
    setup(props, ctx) {
      const state = DetectionView.setup(props, ctx)
      state.subTab.value = 'engine'
      configure(state)
      return state
    },
  }, { cfg, frame: null, status, activeModel: null, saving: false }))
  const first = await render(state => {
    assert.equal(state.inferenceThreads.value, 3)
    assert.equal(cfg.vision.out_of_order_policy, 'drop_stale')
    assert.equal(cfg.vision.target_fps_limit, 0)
  })
  assert.match(first, /3 线程（RK3588 默认）/)
  assert.match(first, /CORE0,CORE1,CORE2/)
  assert.match(first, /不限帧/)
  assert.doesNotMatch(first, />0 FPS<|首次使用建议先选此模式/)
  const manual = await render(state => {
    state.selectInferenceMode('single_core')
    assert.equal(state.inferenceThreads.value, 1)
    cfg.vision.npu_core_mask = 'core1'
    cfg.vision.target_fps_limit = 75
  })
  assert.match(manual, /id="inference-core"/)
  assert.match(manual, /75 FPS/)
  const dual = await render(state => {
    state.inferenceThreads.value = 2
    assert.equal(cfg.vision.inference_mode, 'multi_core')
    cfg.vision.out_of_order_policy = 'reorder_strict'
  })
  assert.match(dual, /CORE0,CORE1/)
  assert.doesNotMatch(dual, /id="inference-core"/)
  await render(state => {
    assert.equal(state.inferenceThreads.value, 2)
    state.inferenceThreads.value = 1
    assert.equal(cfg.vision.inference_mode, 'single_core')
    assert.equal(cfg.vision.npu_core_mask, 'core1')
    state.selectInferenceMode('multi_core')
    assert.equal(state.inferenceThreads.value, 3)
    assert.equal(cfg.vision.out_of_order_policy, 'reorder_strict')
    assert.equal(cfg.vision.target_fps_limit, 75)
    assert.equal(cfg.preview.max_fps, initialPreview)
  })
  console.log('推理出厂默认值、线程切换和帧率设置通过')
} finally {
  await vite.close()
}
