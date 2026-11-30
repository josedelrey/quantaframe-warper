'use strict'
// Run with Electron after scripts/make_demo.py. All outputs stay in outputs/.
const {app,dialog} = require('electron')
const path = require('node:path')
const fs = require('node:fs')
const root = path.resolve(__dirname,'..')
const demo = path.join(root,'outputs/demo')
let opens = -1
let finished = false
dialog.showOpenDialog = async () => ({canceled:false,filePaths:[path.join(demo, opens < 0 ? (opens++, 'missing.mov') : ['motion.mp4','eye.png'][opens++])]})
dialog.showSaveDialog = async () => ({canceled:false,filePath:path.join(demo,'ui-export.mp4')})
dialog.showErrorBox = (title,message) => { console.error(title,message); app.exit(1) }
app.on('browser-window-created', (_, window) => {
  window.webContents.once('did-finish-load', async () => {
    try {
      const result = await window.webContents.executeJavaScript(`(async () => {
        const wait = async (predicate) => {
          const end = Date.now() + 30000
          while (!predicate()) { if (Date.now() > end) throw Error('Timeout: ' + document.querySelector('#status').textContent); await new Promise(r => setTimeout(r,30)) }
        }
        console.info('renderer logging smoke: info')
        console.warn('renderer logging smoke: warning')
        console.error('renderer logging smoke: error')
        console.debug('renderer logging smoke: debug')
        console.info('session redaction smoke: ' + location.href)
        const click = id => document.getElementById(id).click()
        const backend = document.getElementById('processing-backend')
        await wait(() => !backend.disabled)
        const gpu = !backend.options[1].disabled
        if (backend.value !== (gpu ? 'cuda' : 'cpu')) throw Error('Wrong default backend')
        if (${process.env.QUANTAFRAME_SMOKE_REQUIRE_GPU === '1'} && !gpu) throw Error('GPU was required for this smoke test')
        click('video'); await wait(() => !busy && document.querySelector('#empty').textContent.includes('Could not load'))
        if (document.querySelector('#empty').hidden || info) throw Error('Import failure was hidden')
        click('video'); await wait(() => !busy && !!info && !rendering)
        if (info.frames !== 72) throw Error('Wrong frame count')
        const realFetch = window.fetch
        const played = []
        window.fetch = async (url, options) => {
          if (url === '/api/playback') {
            played.push(JSON.parse(options.body).frame)
            if (played.length === 1) await new Promise(resolve => setTimeout(resolve, 240))
          }
          return realFetch(url, options)
        }
        click('play'); await wait(() => !playback && !rendering)
        window.fetch = realFetch
        if (current !== info.frames - 1 || played.length < 2 || played[1] <= played[0] + 1) {
          throw Error('Playback did not catch up after a slow frame')
        }
        seek(0); await wait(() => !rendering)
        click('assets'); await wait(() => !busy && Object.keys(project.assets).length === 1)
        const rect = canvas.getBoundingClientRect()
        const transfer = new DataTransfer(); transfer.setData('text/plain','eye.png')
        canvas.dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:transfer,clientX:rect.left+rect.width/2,clientY:rect.top+rect.height/2}))
        await wait(() => !rendering && project.placements.length === 1)
        if (project.placements[0].duration !== info.frames || document.getElementById('duration').valueAsNumber !== info.frames) {
          throw Error('New placement duration did not match the video frame count')
        }
        if (project.placements[0].transport !== 'material') throw Error('New placement did not use material memory')
        const originalCapture = transform.setPointerCapture.bind(transform); transform.setPointerCapture = () => {}
        transform.dispatchEvent(new PointerEvent('pointerdown',{pointerId:1,clientX:rect.left+rect.width/2,clientY:rect.top+rect.height/2}))
        transform.dispatchEvent(new PointerEvent('pointermove',{pointerId:1,clientX:rect.left+rect.width/2+10,clientY:rect.top+rect.height/2+5}))
        transform.dispatchEvent(new PointerEvent('pointerup',{pointerId:1}))
        if (project.placements[0].x <= info.width/2) throw Error('Pointer drag did not move placement')
        const box = transform.getBoundingClientRect()
        const corner = transform.querySelector('.se')
        corner.dispatchEvent(new PointerEvent('pointerdown',{bubbles:true,pointerId:2,clientX:box.right,clientY:box.bottom}))
        transform.dispatchEvent(new PointerEvent('pointermove',{pointerId:2,clientX:box.right+20,clientY:box.bottom+20}))
        transform.dispatchEvent(new PointerEvent('pointerup',{pointerId:2}))
        if (project.placements[0].scale <= 1) throw Error('Corner did not scale placement')
        const rotate = transform.querySelector('.rotate'), box2 = transform.getBoundingClientRect()
        const cx = box2.left + box2.width/2, cy = box2.top + box2.height/2
        rotate.dispatchEvent(new PointerEvent('pointerdown',{bubbles:true,pointerId:3,clientX:cx,clientY:box2.top-24}))
        transform.dispatchEvent(new PointerEvent('pointermove',{pointerId:3,clientX:box2.right+24,clientY:cy}))
        transform.dispatchEvent(new PointerEvent('pointerup',{pointerId:3}))
        if (Math.abs(project.placements[0].rotation) < 10) throw Error('Handle did not rotate placement')
        transform.setPointerCapture = originalCapture
        for (const [key,value] of [['scale',.7],['rotation',15],['strength',1.2],['duration',60]]) {
          document.getElementById(key).value = value
          document.getElementById(key).dispatchEvent(new Event('change'))
        }
        await wait(() => !rendering)
        const before = canvas.toDataURL()
        document.getElementById('frame').value = 20
        document.getElementById('frame').dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (before === canvas.toDataURL()) throw Error('Scrubbing did not change preview')
        const mode = document.getElementById('transport-mode')
        mode.value = 'warp'; mode.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (project.placements[0].transport !== 'warp' || !document.getElementById('recovery').disabled) throw Error('Original warp was not selectable')
        seek(20); await wait(() => !rendering)
        click('play'); await wait(() => !playback && !rendering)
        mode.value = 'material'; mode.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (document.getElementById('recovery').disabled) throw Error('Material controls did not return')
        mode.value = 'pixels'; mode.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (project.placements[0].transport !== 'pixels' || !document.getElementById('recovery').disabled) throw Error('Pixel memory was not selectable')
        seek(20); await wait(() => !rendering)
        if (!document.getElementById('empty').hidden) throw Error('Pixel memory preview failed')
        click('play'); await wait(() => !playback && !rendering)
        if (current !== info.frames - 1) throw Error('Pixel memory playback did not reach the end')
        seek(20); await wait(() => !rendering)
        mode.value = 'paint'; mode.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        const paintSettings = document.getElementById('paint-settings')
        if (paintSettings.hidden || current !== 20) throw Error('Paint controls or frame did not load')
        const layers = document.getElementById('paint_layers')
        if (layers.valueAsNumber !== 1 || layers.disabled) throw Error('Wrong default particle layers')
        layers.value = 2; layers.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (project.placements[0].paint_layers !== 2 || current !== 20) throw Error('Particle layers did not apply')
        for (const [key, value] of [['viscosity', .8], ['cohesion', .6], ['inertia', .4]]) {
          const input = document.getElementById(key)
          input.value = value
          input.dispatchEvent(new Event('change'))
          await wait(() => !rendering)
          if (project.placements[0][key] !== value || current !== 20) throw Error('Paint setting did not apply in place')
        }
        const recovery = document.getElementById('recovery')
        if (recovery.disabled || recovery.valueAsNumber !== 0) throw Error('Paint recovery was not editable')
        recovery.value = .65
        recovery.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (project.placements[0].paint_recovery !== .65 || project.placements[0].recovery !== .15 || current !== 20) {
          throw Error('Paint recovery did not apply separately from Cloth at the current frame')
        }
        const coverage = document.getElementById('paint-coverage')
        if (coverage.value !== 'particles' || coverage.disabled) throw Error('Original paint coverage was not selected')
        coverage.value = 'motion'; coverage.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (project.placements[0].paint_coverage !== 'motion' || current !== 20) throw Error('Motion fill did not apply')
        coverage.value = 'particles'; coverage.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        if (project.placements[0].paint_coverage !== 'particles') throw Error('Cannot return to particle coverage')
        coverage.value = 'motion'; coverage.dispatchEvent(new Event('change'))
        await wait(() => !rendering)
        click('play'); await wait(() => !playback && !rendering)
        if (current !== info.frames - 1 || !document.getElementById('empty').hidden) throw Error('Paint playback failed')
        if (gpu) {
          const frame = current, placement = project.placements[0]
          const savedFetch = window.fetch
          window.fetch = (url, options) => {
            if (url === '/api/prepare_start') throw Error('Changing backend reimported the video')
            return savedFetch(url, options)
          }
          const switchBackend = async value => {
            backend.value = value
            backend.dispatchEvent(new Event('change'))
            await wait(() => !busy && !rendering)
            if (backend.value !== value || current !== frame || project.placements[0] !== placement) {
              throw Error('Backend switch did not preserve the current edit')
            }
          }
          await switchBackend('cpu')
          click('export'); await wait(() => !busy && document.querySelector('#status').textContent.startsWith('Exported'))
          await switchBackend('cuda')
          window.fetch = savedFetch
        }
        click('export'); await wait(() => !busy && document.querySelector('#status').textContent.startsWith('Exported'))
        document.querySelector('#layers button').click(); await wait(() => !rendering)
        document.getElementById('frame').value = 20
        document.getElementById('frame').dispatchEvent(new Event('change')); await wait(() => !rendering)
        const source = project.placements[0]
        const target = {...source, start:1, duration:12, x:4, y:8, scale:.5, rotation:42,
          brightness:.3, contrast:.8, saturation:.7, hue:35, opacity:.4,
          strength:-1, transport:'warp', recovery:.3, viscosity:.2, cohesion:.1,
          inertia:.9, paint_recovery:.5, paint_coverage:'particles', paint_layers:1}
        const individual = ['start','duration','x','y','scale','rotation','brightness','contrast','saturation','hue','opacity']
        const shared = ['strength','transport','recovery','viscosity','cohesion','inertia','paint_recovery','paint_coverage','paint_layers']
        const original = Object.fromEntries(individual.map(key => [key,target[key]]))
        project.placements.push(target); selected = 0; sync(); click('apply-all')
        for (const key of individual) if (target[key] !== original[key]) throw Error('Apply all changed individual setting ' + key)
        for (const key of shared) if (target[key] !== source[key]) throw Error('Apply all did not copy ' + key)
        project.placements.pop(); sync(); requestRender(); await wait(() => !rendering)
        return {frames:info.frames,placements:project.placements.length,bridge:!!window.desktop,status:document.querySelector('#status').textContent}
      })()`)
      fs.writeFileSync(path.join(demo,'ui-smoke.png'),(await window.webContents.capturePage()).toPNG())
      if (!fs.statSync(path.join(demo,'ui-export.mp4')).size) throw Error('Empty export')
      console.log(JSON.stringify(result))
      finished = true
      window.destroy()
      app.quit()
    } catch (error) { console.error(error); window.destroy(); app.exit(1) }
  })
})
setTimeout(() => { if (!finished) { console.error('Desktop smoke timed out'); app.exit(1) } },60000).unref()
require('../desktop/main.cjs')
