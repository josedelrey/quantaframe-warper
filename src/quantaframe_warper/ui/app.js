'use strict'
const $ = id => document.getElementById(id)
const token = new URLSearchParams(location.search).get('token')
let project = {version:1,video:'',assets:{},placements:[]}
let info, selected = -1, current = 0, playback = null, busy = false
let selection = new Set(), anchor = -1, projectPath = null
let layerDrag = null, suppressLayerClick = false
let backendState
let revision = 0, pending = null, rendering = false, drag = null, dirty = false
const paintDefaults = {viscosity:0.55,cohesion:0.25,inertia:0.2,paint_layers:1}
const paintControls = Object.keys(paintDefaults)
const colorDefaults = {brightness:0,contrast:1,saturation:1,hue:0,opacity:1}
const controls = ['start','duration','x','y','scale','rotation','strength','recovery',...paintControls,...Object.keys(colorDefaults)]
const sliderRanges = {
  start:[0,1,1], duration:[1,1,1], x:[-100,100,1], y:[-100,100,1],
  scale:[0.001,5,0.001], rotation:[-360,360,1], strength:[-20,20,0.1],
  recovery:[0,1,0.01], paint_layers:[1,8,1], viscosity:[0,1,0.01],
  cohesion:[0,1,0.01], inertia:[0,1,0.01], brightness:[-1,1,0.01],
  contrast:[0,2,0.01], saturation:[0,2,0.01], hue:[-180,180,1], opacity:[0,1,0.01]
}
for (const key of controls) {
  const number = $(key), label = number.parentElement
  const row = document.createElement('span'), slider = document.createElement('input')
  row.className = 'numeric-control'
  slider.type = 'range'; slider.id = `${key}-slider`
  ;[slider.min, slider.max, slider.step] = sliderRanges[key]
  slider.setAttribute('aria-label', label.childNodes[0].textContent.trim())
  label.insertBefore(row, number); row.append(slider, number)
  slider.oninput = () => { number.value = slider.value; number.dispatchEvent(new Event('change')) }
}
function syncSliders() {
  for (const key of controls) {
    const number = $(key), slider = $(`${key}-slider`)
    let [min,max] = sliderRanges[key]
    if (info) {
      if (key === 'start') max = info.frames - 1
      if (key === 'duration') max = Math.max(info.frames, Number(number.value) || 0)
      if (key === 'x' || key === 'y') {
        const dimension = key === 'x' ? info.width : info.height
        min = -dimension; max = dimension * 2
      }
    }
    const value = number.valueAsNumber
    if (Number.isFinite(value)) { min = Math.min(min,value); max = Math.max(max,value) }
    if (max <= min) max = min + 1
    slider.min = min; slider.max = max; slider.disabled = number.disabled
    if (Number.isFinite(value)) slider.value = value
  }
}
const transportHelp = {
  material:'A flexible mesh keeps hidden colors through compression. Shape recovery smooths local distortion.',
  paint:'Paint moves in streaks. Nearby particles share motion while keeping their own colors.',
  pixels:'Pixels move independently. Hidden colors can reappear as pixels spread apart.'
}
const canvas = $('preview'), context = canvas.getContext('2d'), transform = $('transform')
const assetSizes = {}
window.addEventListener('error', event => console.error('Uncaught UI error:', event.error?.stack || event.message))
window.addEventListener('unhandledrejection', event => console.error('Unhandled UI rejection:', event.reason?.stack || String(event.reason)))
function status(text) {
  if ($('status').textContent !== text) console.info(text)
  $('status').textContent = text
}
function notice(text) { $('empty').textContent = text; $('empty').hidden = false }
function failure(error) { console.error(error.stack || error.message); status(error.message); notice(`Could not load or process video: ${error.message}`) }
async function api(method, data, binary = false) {
  const response = await fetch(`/api/${method}`, {method:'POST',headers:{'Content-Type':'application/json','X-Session-Token':token},body:JSON.stringify(data)})
  if (response.ok && binary) return response.blob()
  const result = await response.json()
  if (!response.ok) throw Error(result.error || 'Request failed')
  return result
}
async function choose(kind) {
  if (window.desktop) return window.desktop.choose(kind)
  const path = prompt(`Enter an absolute local ${kind === 'assets' ? 'PNG path (one at a time)' : kind + ' path'}`)
  return path ? [path] : []
}
async function action(work) {
  if (busy) return
  busy = true
  stop()
  syncBackend()
  document.querySelectorAll('header button').forEach(b => { b.disabled = true })
  try { await work() } catch (error) { failure(error) }
  finally { busy = false; sync(); document.querySelectorAll('header button').forEach(b => { b.disabled = false }) }
}
function stop() { playback = null; $('play').textContent = 'Play' }
function syncTimeline() {
  $('timeline').value = current
  $('frame').value = current
  updateTransform()
}
function syncBackend() {
  const selector = $('processing-backend')
  selector.disabled = busy || !backendState
  selector.options[1].disabled = !backendState?.gpu_available
  if (backendState) selector.value = backendState.backend
}
function sync() {
  syncBackend()
  syncTimeline()
  $('time').textContent = `/ ${info ? info.frames - 1 : 0}`
  const p = project.placements[selected]
  for (const key of controls) { $(key).disabled = !p || busy; $(key).value = p ? (p[key] ?? paintDefaults[key] ?? colorDefaults[key] ?? (key === 'recovery' ? 0.15 : '')) : '' }
  $('transport-mode').disabled = !p || busy
  $('transport-mode').value = p ? (p.transport || 'warp') : 'material'
  $('recovery').disabled = !p || busy || !['material','paint'].includes(p.transport)
  if (p?.transport === 'paint') $('recovery').value = p.paint_recovery ?? 0
  $('paint-settings').hidden = p?.transport !== 'paint'
  $('paint-coverage').disabled = busy || p?.transport !== 'paint'
  $('paint-coverage').value = p?.paint_coverage ?? 'particles'
  for (const key of paintControls) $(key).disabled = busy || p?.transport !== 'paint'
  syncSliders()
  const help = p && transportHelp[p.transport]
  $('transport-help').hidden = !help
  $('transport-help').textContent = help || ''
  $('layers').replaceChildren()
  project.placements.map((p,index) => ({p,index})).reverse().forEach(({p,index}) => {
    const row = document.createElement('div'), button = document.createElement('button'), remove = document.createElement('button')
    row.className = `layer-row${selection.has(index) ? ' selected' : ''}`
    row.dataset.index = index
    button.className = 'layer-name'
    button.textContent = `${index + 1}. ${p.asset} @ ${p.start}`
    button.title = 'Select or drag to reorder'
    button.onclick = event => {
      if (busy || suppressLayerClick) return
      stop()
      if (event.shiftKey && anchor >= 0) {
        selection = new Set(Array.from({length:Math.abs(index-anchor)+1}, (_,i) => Math.min(index,anchor)+i))
      } else if (event.ctrlKey || event.metaKey) {
        if (selection.has(index)) selection.delete(index); else selection.add(index)
        anchor = index
      } else { selection = new Set([index]); anchor = index }
      selected = selection.has(index) ? index : (selection.values().next().value ?? -1)
      if (selected >= 0) current = project.placements[selected].start
      sync(); requestRender()
    }
    remove.className = 'layer-remove'; remove.textContent = '×'
    remove.setAttribute('aria-label', `Remove ${p.asset} layer`)
    remove.disabled = busy
    remove.onclick = () => removeLayers(new Set([index]))
    button.onpointerdown = event => {
      if (busy || event.button !== 0) return
      layerDrag = {pointer:event.pointerId, x:event.clientX, y:event.clientY, index, active:false}
      button.setPointerCapture(event.pointerId)
    }
    button.onpointermove = event => {
      if (!layerDrag || layerDrag.pointer !== event.pointerId || busy) return
      if (!layerDrag.active) {
        if (Math.hypot(event.clientX-layerDrag.x,event.clientY-layerDrag.y) < 5) return
        if (!selection.has(index)) { selection = new Set([index]); selected = anchor = index }
        Object.assign(layerDrag, {active:true,
          items:[...selection].sort((a,b) => b-a).map(i => project.placements[i]),
          selected:project.placements[selected], anchor:project.placements[anchor]})
        for (const element of $('layers').children) element.classList.toggle('selected', selection.has(Number(element.dataset.index)))
      }
      const target = document.elementFromPoint(event.clientX,event.clientY)?.closest('.layer-row')
      for (const element of $('layers').children) element.classList.remove('drop-before','drop-after')
      layerDrag.target = target
      if (target) {
        layerDrag.after = event.clientY >= target.getBoundingClientRect().top + target.offsetHeight / 2
        target.classList.add(layerDrag.after ? 'drop-after' : 'drop-before')
      }
    }
    button.onpointerup = event => {
      if (!layerDrag || layerDrag.pointer !== event.pointerId) return
      if (layerDrag.active) {
        suppressLayerClick = true
        setTimeout(() => { suppressLayerClick = false },0)
        if (layerDrag.target) {
          const targetIndex = Number(layerDrag.target.dataset.index)
          const visual = [...project.placements].reverse()
          let insertion = visual.indexOf(project.placements[targetIndex]) + (layerDrag.after ? 1 : 0)
          insertion -= visual.slice(0,insertion).filter(item => layerDrag.items.includes(item)).length
          const remaining = visual.filter(item => !layerDrag.items.includes(item))
          remaining.splice(insertion,0,...layerDrag.items)
          project.placements = remaining.reverse()
          selected = project.placements.indexOf(layerDrag.selected)
          anchor = project.placements.indexOf(layerDrag.anchor)
          selection = new Set(layerDrag.items.map(item => project.placements.indexOf(item)))
          dirty = true; stop(); requestRender()
        }
        layerDrag = null; sync()
      } else layerDrag = null
    }
    button.onpointercancel = () => { layerDrag = null; sync() }
    row.append(button, remove); $('layers').append(row)
  })
}
async function library() {
  $('library').replaceChildren()
  for (const [name,path] of Object.entries(project.assets)) {
    const result = await api('asset',{path})
    assetSizes[name] = {width:result.width,height:result.height}
    const image = document.createElement('img')
    image.src = result.url; image.title = name; image.alt = name; image.draggable = true
    image.ondragstart = event => { event.dataTransfer.setData('text/plain',name) }
    $('library').append(image)
  }
}
async function prepare() {
  revision++; pending = null
  notice('Opening video…')
  status('Opening video…')
  // Validate thumbnails before replacing the current engine or timeline state.
  await library()
  const {id} = await api('prepare_start',{project})
  let nextInfo
  while (true) {
    const job = await api('prepare_status',{id})
    if (job.state === 'error') throw Error(job.error)
    if (job.state === 'done') { nextInfo = job.result; break }
    const phase = {opening:'Opening video',decode:'Decoding and analyzing video',vectors:'Extracting codec vectors',cache:'Loading cached video analysis'}[job.phase] || job.phase
    const text = `${phase} · ${job.completed}${job.total ? ' / ' + job.total : ''} frames. High-resolution clips can take several minutes.`
    status(text); notice(text)
    await new Promise(resolve => setTimeout(resolve,250))
  }
  info = nextInfo
  if (backendState) backendState.backend = info.backend
  canvas.width = info.width; canvas.height = info.height
  canvas.style.aspectRatio = `${info.width} / ${info.height}`
  $('timeline').max = $('frame').max = info.frames - 1
  current = 0; selected = -1; selection.clear(); anchor = -1
  sync(); notice('Rendering first frame…'); requestRender()
  status(`${info.width} × ${info.height} · ${info.frames} frames · ${info.fps.toFixed(3)} fps · ${info.vectors} codec vectors`)
}
function requestRender(frame = current, session = null) {
  if (!info) return
  revision++; pending = {frame, session}
  if (!rendering) void renderLoop()
}
async function loadFrame(frame, session) {
  if (session) return {image:await createImageBitmap(await api('playback', {project, frame}, true))}
  const result = await api('render', {project, frame})
  const image = new Image()
  image.src = result.url
  await image.decode()
  return {image, backend:result.backend}
}
async function renderLoop() {
  rendering = true
  while (pending) {
    const {frame, session} = pending
    pending = null
    const ticket = revision
    try {
      const {image, backend} = await loadFrame(frame, session)
      if (ticket === revision && (!session || session === playback)) {
        if (backendState && backend && backend !== backendState.backend) {
          backendState.backend = backend
          syncBackend()
        }
        if (canvas.width !== image.width || canvas.height !== image.height) {
          canvas.width = image.width; canvas.height = image.height
        }
        context.drawImage(image,0,0)
        $('empty').hidden = true
        current = frame
        if (session && current === info.frames - 1) stop()
        syncTimeline()
      }
      image.close?.()
    } catch (error) {
      if (ticket === revision && (!session || session === playback)) { failure(error); stop() }
    }
  }
  rendering = false
}
function seek(value) {
  if (!info || busy) return
  stop(); current = Math.max(0, Math.min(info.frames - 1, Math.round(Number(value) || 0))); sync(); requestRender()
}
$('timeline').oninput = event => seek(event.target.value)
$('frame').onchange = event => seek(event.target.value)
$('back').onclick = () => seek(current - 1)
$('next').onclick = () => seek(current + 1)
function tickPlayback(session, now) {
  if (session !== playback) return
  if (!rendering) {
    const time = info.timestamps[session.frame] + (now - session.started) / 1000
    let left = current, right = info.frames - 1
    while (left < right) {
      const mid = Math.ceil((left + right) / 2)
      if (info.timestamps[mid] <= time) left = mid
      else right = mid - 1
    }
    if (left > current) requestRender(left, session)
  }
  requestAnimationFrame(now => tickPlayback(session, now))
}
$('play').onclick = () => {
  if (!info || busy) return
  if (playback) {
    stop()
    syncTimeline()
    return
  }
  if (info.frames < 2) return
  const restart = current === info.frames - 1
  const session = {frame:restart ? 0 : current, started:performance.now()}
  playback = session
  $('play').textContent = 'Pause'
  if (restart) requestRender(0, session)
  requestAnimationFrame(now => tickPlayback(session, now))
}
$('video').onclick = () => action(async () => {
  const [path] = await choose('video'); if (!path) return
  if (dirty && !confirm('Discard unsaved changes?')) return
  const previous = project
  project = {version:1,video:path,assets:project.assets,placements:[]}
  try { await prepare(); projectPath = null; dirty = true } catch (error) { project = previous; throw error }
})
$('processing-backend').onchange = event => {
  const backend = event.target.value
  return action(async () => {
    revision++; pending = null
    try {
      backendState = await api('backend_set', {backend})
      status(`Using ${backend === 'cuda' ? 'GPU' : 'CPU'} backend`)
    } catch (error) {
      status(error.message)
    }
    requestRender()
  })
}
$('assets').onclick = () => action(async () => {
  for (const path of await choose('assets')) {
    await api('asset',{path})
    const base = path.split(/[\\/]/).pop()
    let name = base, suffix = 2
    while (name in project.assets) name = `${base} (${suffix++})`
    project.assets[name] = path; dirty = true
  }
  await library()
})
$('export').onclick = () => action(async () => {
  if (!info) throw Error('Import a video first')
  const [path] = await choose('export'); if (!path) return
  const progress = $('export-progress')
  progress.hidden = false; progress.value = 0
  try {
    const {id} = await api('export_start',{path,project})
    while (true) {
      const job = await api('export_status',{id})
      if (job.state === 'error') throw Error(job.error)
      if (job.state === 'done') {
        if (backendState) backendState.backend = job.result.backend
        progress.value = 100; status(`Exported ${path}`); break
      }
      const percent = job.total ? Math.floor(100 * job.completed / job.total) : 0
      progress.value = percent
      status(percent === 100 ? 'Finalizing export…' : `Exporting: ${percent}% (${job.completed} / ${job.total || '…'} frames)`)
      await new Promise(resolve => setTimeout(resolve,250))
    }
  } finally { progress.hidden = true }
})
function removeLayers(indices) {
  if (busy || !indices.size) return
  const keepSelection = [...selection].filter(index => !indices.has(index)).map(index => project.placements[index])
  const previous = project.placements[selected], previousAnchor = project.placements[anchor]
  project.placements = project.placements.filter((_,index) => !indices.has(index))
  selection = new Set(keepSelection.map(item => project.placements.indexOf(item)))
  selected = project.placements.indexOf(previous)
  if (selected < 0) selected = selection.values().next().value ?? -1
  anchor = project.placements.indexOf(previousAnchor)
  if (anchor < 0) anchor = selected
  dirty = true; stop(); sync(); requestRender()
}
for (const key of controls) $(key).onchange = () => {
  if (busy || selected < 0) return
  const p = project.placements[selected], value = $(key).valueAsNumber
  if (!Number.isFinite(value) || (['start','duration'].includes(key) && !Number.isInteger(value)) ||
      (key === 'start' && (value < 0 || value >= info.frames)) ||
      (key === 'duration' && value < 1) || (key === 'scale' && (value < .001 || value > 100)) ||
      (key === 'paint_layers' && (!Number.isInteger(value) || value < 1 || value > 8)) ||
      ((key === 'recovery' || (paintControls.includes(key) && key !== 'paint_layers')) && (value < 0 || value > 1)) ||
      (key === 'strength' && Math.abs(value) > 20) ||
      (key === 'brightness' && Math.abs(value) > 1) ||
      (['contrast','saturation'].includes(key) && (value < 0 || value > 2)) ||
      (key === 'hue' && Math.abs(value) > 180) || (key === 'opacity' && (value < 0 || value > 1))) { sync(); return }
  const setting = key === 'recovery' && p.transport === 'paint' ? 'paint_recovery' : key
  p[setting] = value
  if (key !== 'recovery' && !paintControls.includes(key) && !(key in colorDefaults)) current = p.start
  dirty = true; stop(); sync(); requestRender()
}
$('transport-mode').onchange = () => {
  if (busy || selected < 0) return
  const p = project.placements[selected]
  p.transport = $('transport-mode').value
  p.recovery ??= 0.15
  dirty = true; stop(); sync(); requestRender()
}
$('paint-coverage').onchange = () => {
  if (busy || selected < 0) return
  project.placements[selected].paint_coverage = $('paint-coverage').value
  dirty = true; stop(); sync(); requestRender()
}
function frameGeometry() {
  const rect = canvas.getBoundingClientRect()
  // object-fit:contain can letterbox within the CSS canvas box.
  const scale = Math.min(rect.width / canvas.width, rect.height / canvas.height)
  return {
    left:rect.left + (rect.width - canvas.width * scale) / 2,
    top:rect.top + (rect.height - canvas.height * scale) / 2,
    xScale:canvas.width * scale / info.width,
    yScale:canvas.height * scale / info.height
  }
}
function point(event) {
  const {left,top,xScale,yScale} = frameGeometry()
  return {x:(event.clientX - left) / xScale, y:(event.clientY - top) / yScale}
}
canvas.ondragover = event => { if (info && !busy) event.preventDefault() }
canvas.ondrop = async event => {
  event.preventDefault(); if (!info || busy) return
  const {x,y} = point(event)
  const path = event.dataTransfer.getData('application/x-qfw-path')
  let asset = event.dataTransfer.getData('text/plain')
  if (path) { try { asset = await addAsset(path) } catch (error) { failure(error); return } }
  if (!(asset in project.assets)) return
  stop(); project.placements.push({asset,start:current,duration:info.frames,x,y,scale:1,rotation:0,strength:1,transport:'material',recovery:0.15})
  selected = project.placements.length - 1; selection = new Set([selected]); anchor = selected; dirty = true; sync(); requestRender()
}
function updateTransform() {
  const p = project.placements[selected], size = p && assetSizes[p.asset]
  transform.hidden = !info || !p || !size || current !== p.start || busy || !!playback
  if (transform.hidden) return
  const stage = $('stage').getBoundingClientRect()
  const {left,top,xScale,yScale} = frameGeometry()
  const width = size.width * p.scale * xScale, height = size.height * p.scale * yScale
  Object.assign(transform.style,{width:`${width}px`,height:`${height}px`,
    left:`${left - stage.left + p.x * xScale - width / 2}px`,
    top:`${top - stage.top + p.y * yScale - height / 2}px`,
    transform:`rotate(${p.rotation}deg)`})
}
async function selectAt(event) {
  if (!info || busy || event.button !== 0) return false
  const xy = point(event), frame = current, ticket = revision
  const {index} = await api('hit_test', {project, frame, ...xy})
  if (ticket !== revision || frame !== current || index === null) return false
  selected = index; selection = new Set([index]); anchor = index
  sync()
  return true
}
canvas.onpointerdown = event => { void selectAt(event).catch(failure) }
window.addEventListener('resize', updateTransform)
transform.onpointerdown = event => {
  if (busy || selected < 0 || event.button !== 0) return
  event.preventDefault(); stop()
  const p = project.placements[selected], xy = point(event)
  const dx = xy.x - p.x, dy = xy.y - p.y
  drag = {xy,x:p.x,y:p.y,scale:p.scale,rotation:p.rotation,
    distance:Math.hypot(dx,dy), angle:Math.atan2(dy,dx), mode:event.target.dataset.mode || 'move', moved:false}
  transform.setPointerCapture(event.pointerId)
}
transform.onpointermove = event => {
  if (!drag || busy) return
  const p = project.placements[selected], xy = point(event)
  if (Math.hypot(xy.x - drag.xy.x, xy.y - drag.xy.y) < 1 && !drag.moved) return
  drag.moved = true
  if (drag.mode === 'rotate') {
    p.rotation = drag.rotation + (Math.atan2(xy.y - drag.y,xy.x - drag.x) - drag.angle) * 180 / Math.PI
  } else if (drag.mode === 'scale') {
    p.scale = Math.max(.001,Math.min(100,drag.scale * Math.hypot(xy.x - drag.x,xy.y - drag.y) / Math.max(drag.distance,1)))
  } else { p.x = drag.x + xy.x - drag.xy.x; p.y = drag.y + xy.y - drag.xy.y }
  dirty = true; sync(); requestRender()
}
transform.onpointerup = event => {
  if (drag && !drag.moved && drag.mode === 'move') void selectAt(event).catch(failure)
  drag = null
}
transform.onpointercancel = () => { drag = null }

$('apply-all').onclick = () => {
  if (busy || selected < 0) return
  const source = project.placements[selected]
  const keys = ['strength','transport','recovery','viscosity','cohesion','inertia','paint_recovery','paint_coverage','paint_layers']
  for (const target of project.placements) for (const key of keys) {
    if (source[key] === undefined) delete target[key]; else target[key] = source[key]
  }
  dirty = true; stop(); sync(); requestRender()
}
$('save-project').onclick = () => action(async () => {
  if (!info) throw Error('Import a video first')
  if (!window.desktop) throw Error('Project files require the desktop app')
  const path = projectPath || (await choose('save-project'))[0]
  if (!path) return
  await window.desktop.saveProject(path, {format:'quantaframe-warper',version:1,project,frame:current,selected,selection:[...selection]})
  projectPath = path; dirty = false; status(`Saved ${path}`)
})
$('open-project').onclick = () => action(async () => {
  if (!window.desktop) throw Error('Project files require the desktop app')
  const [path] = await choose('open-project'); if (!path) return
  if (dirty && !confirm('Discard unsaved changes?')) return
  const saved = await window.desktop.readProject(path)
  if (saved.format !== 'quantaframe-warper' || saved.version !== 1 || !saved.project || !Number.isInteger(saved.frame) || saved.frame < 0) throw Error('Invalid project file')
  const previous = project
  project = saved.project
  try {
    await prepare()
    current = Math.min(saved.frame, info.frames - 1)
    selection = new Set((Array.isArray(saved.selection) ? saved.selection : []).filter(index => Number.isInteger(index) && index >= 0 && index < project.placements.length))
    selected = selection.has(saved.selected) ? saved.selected : (selection.values().next().value ?? -1)
    anchor = selected; sync(); requestRender()
    projectPath = path; dirty = false; status(`Opened ${path}`)
  } catch (error) { project = previous; await library(); throw error }
})
let folders = []
function saveFolders() { void window.desktop.saveFolders(folders).catch(error => status(`Cannot save folders: ${error.message}`)) }
async function addAsset(path) {
  let name = Object.keys(project.assets).find(key => project.assets[key] === path)
  if (!name) {
    await api('asset',{path})
    const base = path.split(/[\\/]/).pop(); name = base; let suffix = 2
    while (name in project.assets) name = `${base} (${suffix++})`
    project.assets[name] = path; dirty = true
    await library()
  }
  return name
}
function folderNode(folder, root = false) {
  const details = document.createElement('details'), summary = document.createElement('summary')
  summary.textContent = folder.name || folder.path.split(/[\\/]/).filter(Boolean).pop() || folder.path
  details.append(summary)
  if (root) {
    const remove = document.createElement('button'); remove.textContent = 'Remove folder'
    remove.onclick = event => { event.preventDefault(); folders = folders.filter(path => path !== folder.path); saveFolders(); renderFolders() }
    details.append(remove)
  }
  let loaded = false
  details.ontoggle = async () => {
    if (!details.open || loaded) return
    try {
      const entries = await window.desktop.listFolder(folder.path)
      for (const entry of entries) {
        if (entry.directory) details.append(folderNode(entry))
        else {
          const button = document.createElement('button'); button.textContent = entry.name; button.title = entry.path
          button.draggable = true
          button.ondragstart = event => event.dataTransfer.setData('application/x-qfw-path', entry.path)
          button.onclick = () => action(async () => { await addAsset(entry.path); status(`Added ${entry.name} to PNG assets`) })
          details.append(button)
        }
      }
      loaded = true
    } catch (error) { status(`Cannot open folder: ${error.message}`) }
  }
  if (root) details.open = true
  return details
}
function renderFolders() {
  $('folders').replaceChildren()
  if (!window.desktop) return
  for (const path of folders) $('folders').append(folderNode({path}, true))
}
$('add-folder').onclick = () => action(async () => {
  if (!window.desktop) throw Error('Sticker folders require the desktop app')
  const [path] = await choose('folder'); if (!path || folders.includes(path)) return
  folders.push(path); saveFolders(); renderFolders()
})
if (window.desktop) window.desktop.readFolders().then(saved => {
  folders = Array.isArray(saved) ? saved.filter(path => typeof path === 'string') : []
  renderFolders()
}).catch(error => status(`Cannot load folders: ${error.message}`))

window.addEventListener('keydown', event => {
  if (['INPUT','TEXTAREA','SELECT'].includes(event.target.tagName)) return
  if (event.key === 'Delete' || event.key === 'Backspace') {
    if (selection.size) { event.preventDefault(); removeLayers(selection) }
    return
  }
  if (event.key === 'ArrowRight') { event.preventDefault(); seek(current + 1) }
  if (event.key === 'ArrowLeft') { event.preventDefault(); seek(current - 1) }
})
window.addEventListener('beforeunload', event => { if (dirty) { event.preventDefault(); event.returnValue = '' } })
sync()
api('backend_status', {}).then(state => {
  backendState = state
  if (info) backendState.backend = info.backend
  syncBackend()
}).catch(error => console.error('Could not check processing backends:', error.message))

console.info('Workbench ready')
