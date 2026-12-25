// Interface of the Volume Atlas: scene list, orbit camera, section plane, excavation tool and export.

(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const icons = {
    gallery: '<rect x="3" y="4" width="18" height="16" rx="1"/><path d="M8 4v16"/>',
    keyboard:
        '<rect x="2" y="5" width="20" height="14" rx="2"/><path d="M5 9h1m3 0h1m3 0h1m3 0h1M5 12h1m3 0h1m3 0h1m3 0h1M8 15h8"/>',
    expand: '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5"/>',
    close: '<path d="m6 6 12 12M18 6 6 18"/>',
    home: '<path d="M4 13a8 8 0 1 0 2-6.2L3 10m0-5v5h5"/>',
    play: '<path d="m7 4 13 8-13 8z"/>',
    pause: '<path d="M8 5v14m8-14v14"/>',
    slice: '<path d="m3 13 9-5 9 5-9 5zM4 16l8 5 8-5M4 9l8-5 8 5"/>',
    carve: '<circle cx="12" cy="12" r="8"/><path d="M5 16c3-2 2-8 7-11m-2 14c2-5 5-9 9-10"/>',
    focus: '<path d="M5 18 18 5m-8 0h8v8"/>',
    flip: '<path d="M3 8h17m-4-4 4 4-4 4M21 16H4m4-4-4 4 4 4"/>'
  };
  function drawIcon(el, name) {
    el.innerHTML =
        '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">' +
        icons[name] + '</svg>';
  }
  document.querySelectorAll('i[data-icon]').forEach(el => drawIcon(el, el.dataset.icon));
  const canvas = $('canvas');
  const stage = $('stage');
  const scenes = window.ATLAS_CATALOG || [];
  const qualityOptions = {
    fast: {pixels: 350000, samples: 4},
    balanced: {pixels: 800000, samples: 12},
    fine: {pixels: 1900000, samples: 48}
  };
  const names = {
    beauty: 'Live render',
    material: 'Albedo',
    normals: 'Surface normals',
    steps: 'Traversal cost',
    bricks: 'Brick layout'
  };
  const format = new Intl.NumberFormat('en-US');
  const val = v => Number.isFinite(v) ? format.format(v) : '—';
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const points = new Map();
  const sessions = new Map();
  // Keep the latest volume and the authored source per scene across switches.
  // Undo snapshots share unmodified buffers; charge their full allocation sizes.
  const history = [];
  const undoBudget = 40 * 1024 * 1024;
  let activeSession = null;
  let renderer, rendererError, scene, live = false, token = 0;
  let target, azimuth, elevation, distance, fov, presetDistance;
  let axis = 'y', reverse = true, cut = 0, carve = null, tool = '', spinning = false, inspecting = false;
  let requestID = 0, timer = 0, lastSpin = 0, settling = 0, startTime = 0;
  let pointerStarted = null, lastPinch = null, noticeTimer = 0;

  function setAvailable(enabled) {
    document.querySelectorAll('[data-live]').forEach(el => el.disabled = !enabled);
  }
  function showNotice(message, duration = 0) {
    clearTimeout(noticeTimer);
    $('notice').textContent = message;
    $('notice').hidden = !message;
    if (duration)
      noticeTimer = setTimeout(() => {
        $('notice').hidden = true;
      }, duration);
  }
  function fallback(reason) {
    live = false;
    setAvailable(false);
    setSpin(false);
    setTool('');
    canvas.hidden = true;
    stage.dataset.state = 'static';
    $('view-label').textContent = 'Rendered still';
    $('sampler').textContent = '';
    showNotice('Interactive view unavailable. Showing the saved render.');
    if (reason) console.warn('Interactive view:', reason);
  }
  function setRail(open) {
    $('rail').classList.toggle('open', open);
    $('browse').setAttribute('aria-expanded', open);
  }
  $('browse').onclick = () => setRail(!$('rail').classList.contains('open'));
  $('scrim').onclick = $('close-rail').onclick = () => setRail(false);
  $('help').onclick = () => $('help-dialog').showModal();
  $('close-help').onclick = () => $('help-dialog').close();
  $('help-dialog').addEventListener('click', e => {
    if (e.target === $('help-dialog')) {
      const b = e.target.getBoundingClientRect();
      if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom)
        e.target.close();
    }
  });
  if (!document.documentElement.requestFullscreen) $('fullscreen').hidden = true;
  $('fullscreen').onclick = async () => {
    try {
      if (document.fullscreenElement)
        await document.exitFullscreen();
      else
        await document.documentElement.requestFullscreen();
    } catch {
      showNotice('Fullscreen is unavailable in this window.', 3000);
    }
  };
  document.addEventListener('fullscreenchange', () => {
    const label = document.fullscreenElement ? 'Exit fullscreen' : 'Fullscreen';
    $('fullscreen').lastElementChild.textContent = label;
    $('fullscreen').setAttribute('aria-label', label);
  });
  const sceneButtons = scenes.map((meta, index) => {
    const btn = document.createElement('button');
    btn.className = 'scene-card';
    btn.type = 'button';
    btn.setAttribute('aria-pressed', false);
    const img = document.createElement('img');
    img.alt = '';
    if (meta.preview) img.src = meta.preview;
    const label = document.createElement('span');
    label.className = 'scene-card-name';
    label.textContent = meta.title;
    btn.append(img, label);
    btn.onclick = () => select(index);
    $('scenes').appendChild(btn);
    return btn;
  });
  $('scene-keys').textContent = scenes.length ? '1 – ' + Math.min(9, scenes.length) : '—';
  function eye() {
    const horiz = distance * Math.cos(elevation);
    return [
      target[0] + horiz * Math.cos(azimuth), target[1] + horiz * Math.sin(azimuth),
      target[2] + distance * Math.sin(elevation)
    ];
  }
  function applyCamera(preset = {}) {
    target = preset.target ? preset.target.slice() : scene.dims.map(v => v / 2);
    const from = preset.eye || [scene.dims[0] * 1.3, -scene.dims[1] * 1.2, scene.dims[2] * 1.4];
    const d = from.map((v, i) => v - target[i]);
    presetDistance = distance = Math.hypot(...d) || 1;
    azimuth = Math.atan2(d[1], d[0]);
    elevation = Math.asin(clamp(d[2] / distance, -1, 1));
    fov = preset.fov || 36;
    // Keep an authored landscape composition visible on portrait displays.
    const aspect = stage.clientWidth / Math.max(1, stage.clientHeight);
    if (aspect < 1) distance /= Math.max(.50, aspect);
    setSpin(false);
    invalidate(true);
  }
  function home() {
    inspecting = false;
    axis = 'y';
    reverse = (scene.camera?.eye?.[1] ?? -1) < (scene.camera?.target?.[1] ?? 0);
    cut = 0;
    carve = null;
    $('depth').value = '0';
    $('inspect').hidden = !scene.inspect;
    $('inspect').firstElementChild.textContent = scene.inspect?.label || 'Inspect volume';
    setTool('');
    syncTools();
    applyCamera(scene.camera);
  }
  $('inspect').onclick = () => {
    if (!live || !scene.inspect) return;
    if (inspecting) {
      home();
      return;
    }
    const preset = scene.inspect;
    inspecting = true;
    const cuttingAxis = preset.clipAxis || 'z';
    axis = cuttingAxis.slice(-1);
    reverse = cuttingAxis[0] === '-';
    cut = 100 * (1 - clamp(preset.clip ?? 1, 0, 1));
    carve = null;
    $('depth').value = Math.round(cut);
    $('inspect').firstElementChild.textContent = 'Return to exterior';
    setTool('');
    syncTools();
    applyCamera(preset.camera);
  };
  $('volume-details').onclick = () => {
    if (!scene) return;
    const count = scene.addressable ?? scene.dims.reduce((n, x) => n * x, 1);
    const current = activeSession?.current || scene;
    const bytes = current.geometryBytes;
    const mib = n => (n / 1048576).toLocaleString('en-US', {maximumFractionDigits: 2}) + ' MiB';
    const rows = [
      ['Grid dimensions', scene.dims.join(' × ')], ['Addressable cells', val(count)],
      ['Occupied cells', val(current.filled)], ['Occupancy', (100 * current.filled / count).toFixed(2) + '%'],
      ['Placed 8³ bricks', val(current.bricks)],
      ['Stored unique bricks', val(current.uniqueBricks ?? current.bricks)],
      ['Dense grid at 1 byte/cell', mib(count)]
    ];
    if (Number.isFinite(bytes)) rows.push(['Brick pool + index table', mib(bytes)]);
    if (current.filled !== scene.filled)
      rows.push(['Removed this session', val(scene.filled - current.filled)]);
    $('data-title').textContent = scene.title + ' · Volume data';
    const list = $('data-rows');
    list.replaceChildren();
    rows.forEach(([key, value]) => {
      const row = document.createElement('div'), label = document.createElement('dt'),
            data = document.createElement('dd');
      label.textContent = key;
      data.textContent = value;
      row.append(label, data);
      list.appendChild(row);
    });
    $('data-dialog').showModal();
  };
  $('close-data').onclick = () => $('data-dialog').close();
  function updateStats() {
    const current = activeSession?.current || scene;
    $('filled').textContent = val(current.filled);
    $('bricks').textContent = val(current.bricks);
    $('unique').textContent = val(current.uniqueBricks ?? current.bricks);
    const card = sceneButtons[scenes.indexOf(scene)];
    const edited = current.filled !== scene.filled;
    card.dataset.edited = edited;
    card.title = edited ? scene.title + ' · Edited this session' : scene.title;
  }
  async function select(index) {
    if (!scenes[index]) return;
    const entry = scenes[index], request = ++token;
    setRail(false);
    scene = entry;
    activeSession = sessions.get(entry.id) || null;
    live = false;
    setAvailable(false);
    setTool('');
    setSpin(false);
    points.clear();
    pointerStarted = null;
    lastPinch = null;
    $('scene-title').textContent = entry.title;
    $('scene-description').textContent = entry.description || entry.subtitle || '';
    $('dimensions').textContent = entry.dims.join(' × ');
    updateStats();
    $('preview').alt = entry.title + ', rendered view';
    if (entry.preview) $('preview').src = entry.preview;
    sceneButtons.forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    canvas.hidden = true;
    stage.dataset.state = 'loading';
    $('view-label').textContent = 'Loading voxel data';
    $('sampler').textContent = '';
    showNotice('');
    $('radius').max = Math.max(6, Math.round(Math.min(...entry.dims) * .50));
    $('radius').value = Math.max(2, Math.round(Math.min(...entry.dims) * .14));
    home();
    try {
      if (rendererError) throw rendererError;
      if (!activeSession) {
        const world = await window.loadAtlasScene(entry);
        if (request !== token) return;
        const original = {
          world,
          filled: entry.filled,
          bricks: entry.bricks,
          uniqueBricks: entry.uniqueBricks ?? entry.bricks,
          geometryBytes: entry.geometryBytes
        };
        activeSession = {original, current: original};
        sessions.set(entry.id, activeSession);
      }
      if (!renderer) {
        try {
          renderer = new AtlasRenderer(canvas);
        } catch (error) {
          rendererError = error;
          throw error;
        }
      }
      renderer.setScene(activeSession.current.world);
      live = true;
      stage.dataset.state = 'live';
      setAvailable(true);
      syncTools();
      $('view-label').textContent = names[$('view-mode').value];
      canvas.hidden = false;
      invalidate(true);
    } catch (error) {
      if (request === token) fallback(error);
    }
  }
  function clipAxis() { return (reverse ? '-' : '') + axis; }
  function syncTools() {
    $('depth-value').textContent = Math.round(cut) + '%';
    $('radius-value').textContent = $('radius').value + ' voxels';
    $('clear-carve').disabled = !carve;
    $('clear-section').disabled = cut === 0;
    $('section-tool').classList.toggle('effect', cut > 0);
    const removed = scene.filled - (activeSession?.current.filled ?? scene.filled);
    $('carve-tool').classList.toggle('effect', !!carve || removed > 0);
    const last = lastUndo();
    $('apply-cut').disabled = !live || !carve;
    $('undo-cut').disabled = !live || !last;
    $('undo-cut').textContent = last?.label === 'restore' ? 'Undo restore' : 'Undo cut';
    $('restore-cuts').hidden = !removed;
    $('save-vox').hidden = scene.dims.some(d => d > 256);
    $('save-vox').disabled = !live;
    const persistence =
        $('save-vox').hidden ? 'Edits last for this session.' : 'Save .vox to keep edits after closing.';
    $('edit-state').textContent = removed ? val(removed) + ' cells removed. ' + persistence : persistence;
    $('flip').setAttribute('aria-pressed', reverse);
    document.querySelectorAll('[data-axis]')
        .forEach(el => el.setAttribute('aria-pressed', el.dataset.axis === axis));
    $('carve-hint').textContent = carve
        ? 'Adjust the preview radius, then apply the cut to remove those cells.'
        : 'Click a surface to preview a spherical cut.';
  }
  function setTool(name) {
    tool = name;
    $('section-panel').hidden = tool !== 'section';
    $('carve-panel').hidden = tool !== 'carve';
    $('section-tool').setAttribute('aria-expanded', tool === 'section');
    $('carve-tool').setAttribute('aria-expanded', tool === 'carve');
    canvas.classList.toggle('cutting', tool === 'carve');
  }
  $('section-tool').onclick = () => setTool(tool === 'section' ? '' : 'section');
  $('carve-tool').onclick = () => setTool(tool === 'carve' ? '' : 'carve');
  document.querySelectorAll('.dismiss').forEach(el => el.onclick = () => setTool(''));
  document.querySelectorAll('[data-axis]').forEach(el => el.onclick = () => {
    axis = el.dataset.axis;
    syncTools();
    invalidate(true);
  });
  $('flip').onclick = () => {
    reverse = !reverse;
    syncTools();
    invalidate(true);
  };
  $('depth').oninput = () => {
    cut = Number($('depth').value);
    syncTools();
    invalidate(true);
  };
  $('clear-section').onclick = () => {
    cut = 0;
    $('depth').value = '0';
    syncTools();
    invalidate();
  };
  $('radius').oninput = () => {
    if (carve) carve[3] = Number($('radius').value);
    syncTools();
    if (carve) invalidate(true);
  };
  $('clear-carve').onclick = () => {
    carve = null;
    syncTools();
    invalidate();
  };
  function lastUndo() {
    for (let i = history.length - 1; i >= 0; i--)
      if (history[i].id === scene.id) return history[i];
    return null;
  }
  function remember(before, label) {
    const buffers = new Set([
      before.world.atlas, before.world.indirection, before.world.palette, before.world.probes
    ].filter(Boolean).map(array => array.buffer));
    const bytes = Array.from(buffers).reduce((sum, buffer) => sum + buffer.byteLength, 0);
    history.push({id: scene.id, before, label, bytes});
    let total = history.reduce((sum, item) => sum + item.bytes, 0);
    while (history.length > 16 || total > undoBudget) total -= history.shift().bytes;
  }
  function changeVolume(next) {
    // Restore the last usable world if the graphics driver rejects an upload.
    try {
      renderer.setScene(next.world);
    } catch (error) {
      try {
        renderer.setScene(activeSession.current.world);
      } catch (restoreError) {
        fallback(restoreError);
      }
      throw error;
    }
    activeSession.current = next;
    carve = null;
    updateStats();
    invalidate(true);
  }
  $('apply-cut').onclick = () => {
    if (!live || !carve) return;
    try {
      const before = activeSession.current;
      const result = AtlasEdits.subtract(before.world, carve);
      if (!result.removed) {
        $('edit-state').textContent = 'The preview contains no occupied cells.';
        return;
      }
      const next = {
        world: result.scene,
        filled: before.filled - result.removed,
        bricks: result.bricks,
        uniqueBricks: result.uniqueBricks,
        geometryBytes: result.geometryBytes
      };
      changeVolume(next);
      remember(before, 'cut');
      syncTools();
    } catch (error) {
      $('edit-state').textContent = 'Cut failed. ' + error.message;
    }
  };
  $('undo-cut').onclick = () => {
    const item = lastUndo();
    if (!live || !item) return;
    try {
      changeVolume(item.before);
      history.splice(history.indexOf(item), 1);
      syncTools();
    } catch (error) {
      $('edit-state').textContent = 'Undo failed. ' + error.message;
    }
  };
  $('restore-cuts').onclick = () => {
    if (!live || !activeSession) return;
    try {
      const before = activeSession.current;
      changeVolume(activeSession.original);
      remember(before, 'restore');
      syncTools();
    } catch (error) {
      $('edit-state').textContent = 'Restore failed. ' + error.message;
    }
  };
  $('save-vox').onclick = () => {
    if (!live || !activeSession || scene.dims.some(d => d > 256)) return;
    try {
      const blob = AtlasEdits.exportVox(activeSession.current.world);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = scene.id + (activeSession.current === activeSession.original ? '' : '-edited') + '.vox';
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      $('edit-state').textContent =
          'Exported ' + link.download + ' · ' + val(activeSession.current.filled) + ' cells.';
    } catch (error) {
      $('edit-state').textContent = 'Export failed. ' + error.message;
    }
  };
  $('view-mode').onchange = () => {
    $('view-label').textContent = names[$('view-mode').value];
    invalidate();
  };
  $('quality').onchange = () => invalidate();
  $('home').onclick = home;
  function setSpin(value) {
    if (spinning === value) return;
    spinning = value;
    lastSpin = 0;
    $('spin').setAttribute('aria-pressed', spinning);
    drawIcon($('spin').firstElementChild, spinning ? 'pause' : 'play');
    invalidate(!spinning);
  }
  $('spin').onclick = () => setSpin(!spinning);

  function schedule() {
    if (!requestID && live && !document.hidden) requestID = requestAnimationFrame(frame);
  }
  function invalidate(interacting = false) {
    startTime = performance.now();
    if (interacting) {
      settling = startTime + 150;
      clearTimeout(timer);
      timer = setTimeout(schedule, 170);
    }
    renderer?.reset();
    schedule();
  }
  function frame(now) {
    requestID = 0;
    if (!live || document.hidden) return;
    const moving = spinning || now < settling;
    if (spinning) {
      if (lastSpin) azimuth += Math.min(.09, (now - lastSpin) / 1000) * .20;
      lastSpin = now;
    }
    const option = qualityOptions[$('quality').value];
    const w = Math.max(1, stage.clientWidth), h = Math.max(1, stage.clientHeight);
    const pixels = moving ? Math.min(option.pixels, 260000) : option.pixels;
    const scale = Math.min(window.devicePixelRatio || 1, Math.sqrt(pixels / (w * h)));
    const cw = Math.max(1, Math.round(w * scale)), ch = Math.max(1, Math.round(h * scale));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    try {
      const mode = $('view-mode').value;
      const samples = renderer.render({
        eye: eye(),
        target,
        fov,
        clip: 1 - cut / 100,
        clipAxis: clipAxis(),
        carve,
        mode,
        sun: scene.sun,
        sky: scene.sky,
        exposure: scene.exposure,
        quality: moving ? 'moving' : 'still'
      });
      const budget = mode === 'beauty' ? option.samples : 1;
      const elapsed = Math.max(0, (performance.now() - startTime) / 1000);
      $('sampler').textContent = moving ? 'Navigating'
          : mode === 'beauty'           ? samples + ' spp  ·  ' + elapsed.toFixed(1) + ' s'
                                        : cw + ' × ' + ch;
      if (spinning || (!moving && samples < budget)) schedule();
    } catch (error) {
      fallback(error);
    }
  }
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault();
    rendererError = Error('WebGL context lost');
    fallback(rendererError);
  });
  canvas.addEventListener('webglcontextrestored', () => {
    renderer = null;
    rendererError = null;
    if (scene) select(scenes.indexOf(scene));
  });
  new ResizeObserver(() => {
    if (scene) invalidate(true);
  }).observe(stage);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      if (requestID) cancelAnimationFrame(requestID);
      requestID = 0;
    } else {
      lastSpin = 0;
      schedule();
    }
  });

  function orbit(dx, dy) {
    azimuth -= dx * .006;
    elevation = clamp(elevation + dy * .006, -1.52, 1.52);
  }
  function pan(dx, dy) {
    const factor = 2 * distance * Math.tan(fov * Math.PI / 360) / Math.max(1, stage.clientHeight);
    const sa = Math.sin(azimuth), ca = Math.cos(azimuth), se = Math.sin(elevation), ce = Math.cos(elevation);
    target[0] += factor * (dx * sa - dy * ca * se);
    target[1] += factor * (-dx * ca - dy * sa * se);
    target[2] += factor * dy * ce;
  }
  function zoom(multiplier) {
    distance = clamp(distance * multiplier, Math.max(.5, presetDistance * .012), presetDistance * 8);
  }
  function pinch() {
    const [a, b] = Array.from(points.values());
    return {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y)};
  }
  canvas.oncontextmenu = e => e.preventDefault();
  canvas.onpointerdown = e => {
    if (!live || (e.pointerType === 'mouse' && e.button > 2)) return;
    canvas.focus({preventScroll: true});
    setSpin(false);
    canvas.setPointerCapture(e.pointerId);
    points.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (points.size === 1)
      pointerStarted =
          {x: e.clientX, y: e.clientY, button: e.button, pan: e.shiftKey || e.button !== 0, moved: false};
    if (points.size === 2) {
      pointerStarted.moved = true;
      lastPinch = pinch();
    }
  };
  canvas.onpointermove = e => {
    const prev = points.get(e.pointerId);
    if (!live || !prev || !pointerStarted) return;
    points.set(e.pointerId, {x: e.clientX, y: e.clientY});
    if (points.size > 1) {
      const newPinch = pinch();
      if (lastPinch && newPinch.distance > 0) {
        zoom(lastPinch.distance / newPinch.distance);
        pan(newPinch.x - lastPinch.x, newPinch.y - lastPinch.y);
      }
      lastPinch = newPinch;
    } else {
      if (!pointerStarted.moved && Math.hypot(e.clientX - pointerStarted.x, e.clientY - pointerStarted.y) < 3)
        return;
      pointerStarted.moved = true;
      if (pointerStarted.pan || e.shiftKey)
        pan(e.clientX - prev.x, e.clientY - prev.y);
      else
        orbit(e.clientX - prev.x, e.clientY - prev.y);
    }
    canvas.classList.add('dragging');
    invalidate(true);
  };
  function endPointer(e, cancelled) {
    if (!points.has(e.pointerId)) return;
    if (!cancelled && live && points.size === 1 && pointerStarted && !pointerStarted.moved &&
        !pointerStarted.pan && tool === 'carve') {
      const box = canvas.getBoundingClientRect();
      const x = (e.clientX - box.left) / box.width * 2 - 1, y = 1 - (e.clientY - box.top) / box.height * 2;
      const hit = renderer.pick(eye(), target, fov, x, y, 1 - cut / 100, carve, clipAxis());
      if (hit) {
        carve = [...hit, Number($('radius').value)];
        syncTools();
        showNotice('');
        invalidate();
      } else
        showNotice('Click a visible voxel to place the excavation.', 2000);
    }
    points.delete(e.pointerId);
    if (points.size < 2) lastPinch = null;
    if (!points.size) {
      pointerStarted = null;
      canvas.classList.remove('dragging');
    }
  }
  canvas.onpointerup = e => endPointer(e, false);
  canvas.onpointercancel = e => endPointer(e, true);
  canvas.onlostpointercapture = e => endPointer(e, true);
  canvas.addEventListener('wheel', e => {
    if (!live) return;
    e.preventDefault();
    let delta = e.deltaY;
    if (e.deltaMode === 1) delta *= 16;
    if (e.deltaMode === 2) delta *= stage.clientHeight;
    zoom(Math.exp(clamp(delta * .0015, -.9, .9)));
    invalidate(true);
  }, {passive: false});
  document.addEventListener('keydown', e => {
    if (e.altKey || e.metaKey || e.ctrlKey || $('help-dialog').open || $('data-dialog').open) return;
    if (e.key === 'Escape') {
      setTool('');
      setRail(false);
      return;
    }
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) || e.target.isContentEditable) return;
    if (/^[1-9]$/.test(e.key) && Number(e.key) <= scenes.length) {
      select(Number(e.key) - 1);
      return;
    }
    if (!live) return;
    if (e.key === ' ' && e.target.tagName === 'BUTTON') return;
    switch (e.key.toLowerCase()) {
      case 'h':
        home();
        break;
      case ' ':
        setSpin(!spinning);
        break;
      case 'arrowleft':
        orbit(-12, 0);
        break;
      case 'arrowright':
        orbit(12, 0);
        break;
      case 'arrowup':
        orbit(0, 12);
        break;
      case 'arrowdown':
        orbit(0, -12);
        break;
      case '+':
      case '=':
        zoom(.88);
        break;
      case '-':
      case '_':
        zoom(1.14);
        break;
      default:
        return;
    }
    e.preventDefault();
    invalidate(true);
  });
  if (scenes.length)
    select(0);
  else
    fallback(Error('The scene catalog is empty'));
})();
