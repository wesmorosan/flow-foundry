// Interface of the Flow Foundry exhibit: synchronized playback and the comparison divider.

(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const experimentData = window.FLOW_EXHIBIT;
  const scenes = experimentData.experiments;
  const beauty = $('beauty'), diagnostic = $('diagnostic'), timeline = $('timeline'), stage = $('stage');
  const variant = $('variant');
  const allMedia = [beauty, diagnostic, variant];
  let media = [beauty, diagnostic];
  const iconPaths = {
    play: '<path d="m8 4 12 8-12 8z" fill="currentColor" stroke="none"/>',
    pause: '<path d="M7 5h4v14H7zm6 0h4v14h-4z" fill="currentColor" stroke="none"/>',
    previous: '<path d="M5 5v14m13-14L8 12l10 7z"/>',
    next: '<path d="M19 5v14M6 5l10 7-10 7z"/>',
    expand: '<path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/>'
  };
  function icon(el, key) {
    el.innerHTML =
        '<svg aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" viewBox="0 0 24 24">' +
        iconPaths[key] + '</svg>';
  }
  document.querySelectorAll('i[data-icon]').forEach(el => icon(el, el.dataset.icon));
  $('scene-list').style.setProperty('--count', String(scenes.length));
  const buttons = scenes.map((s, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'scene';
    const img = document.createElement('img');
    img.src = s.posterSrc;
    img.alt = '';
    const name = document.createElement('span');
    name.textContent = s.title;
    b.append(img, name);
    b.onclick = () => load(i);
    $('scene-list').appendChild(b);
    return b;
  });
  const channelButtons =
      Array.from(document.querySelectorAll('[data-channel]')).filter(e => e.tagName === 'BUTTON');
  let current, frame = 0, ready = false, running = false, raf = 0, playSerial = 0, mode = 'beauty';
  let expected = [null, null];
  const whole = new Intl.NumberFormat('en-US');
  if (experimentData.plate) {
    $('study').hidden = false;
    $('study-plate').src = experimentData.plate;
  }
  $('plate-zoom').onclick = () => {
    const full = $('plate-scroll').classList.toggle('full');
    $('plate-zoom').setAttribute('aria-pressed', full);
    $('plate-zoom').textContent = full ? 'Fit to page' : 'View at full resolution';
  };
  function chart() {
    const data = current.telemetry, alt = mode === 'baffle' && current.comparison?.telemetry;
    $('telemetry').hidden = !data;
    if (!data) return;
    const peak = values => values.reduce((a, b) => Math.max(a, b), 1);
    const maximum = Math.max(peak(data.smoke), alt ? peak(alt.smoke) : 1);
    function shape(values) {
      return values
          .map(
              (n, i) => (i ? 'L' : 'M') + (220 * i / (values.length - 1)).toFixed(2) + ' ' +
                  (34 - 32 * n / maximum).toFixed(2))
          .join(' ');
    }
    $('curve-a').setAttribute('d', shape(data.smoke));
    $('curve-b').setAttribute('d', alt ? shape(alt.smoke) : '');
    updateTelemetry();
  }
  function updateTelemetry() {
    const data = current.telemetry;
    if (!data) return;
    const alt = mode === 'baffle' && current.comparison?.telemetry;
    $('smoke').value = whole.format(data.smoke[frame]) + (alt ? ' / ' + whole.format(alt.smoke[frame]) : '');
    $('smoke-label').textContent = alt ? 'Smoke cells · installed / withdrawn' : 'Active smoke cells';
    $('smoke').title = alt ? 'Installed / withdrawn' : 'Cells above the density threshold';
    $('sim-time').textContent = 'Step ' + data.step[frame] + ' · ' + data.time[frame].toFixed(2) + ' s';
    const x = (220 * frame / (data.smoke.length - 1)).toFixed(2);
    $('cursor').setAttribute('x1', x);
    $('cursor').setAttribute('x2', x);
  }
  const fps = () => current.capture.fpsNumerator / current.capture.fpsDenominator;
  const count = () => current.capture.frames;
  function notice(text) {
    $('notice').textContent = text;
    $('notice').hidden = !text;
  }
  function updateControls() {
    $('play').disabled = !ready;
    $('previous').disabled = !ready || frame === 0;
    $('next').disabled = !ready || frame === count() - 1;
    timeline.disabled = !ready;
    channelButtons.forEach(b => b.disabled = !ready);
    $('play').setAttribute('aria-label', running ? 'Pause capture' : 'Play capture');
    icon($('play').firstElementChild, running ? 'pause' : 'play');
  }
  function displayFrame(index) {
    frame = Math.max(0, Math.min(count() - 1, index));
    timeline.value = String(frame);
    $('frame').value = (frame + 1) + ' / ' + count();
    timeline.setAttribute('aria-valuetext', 'Frame ' + (frame + 1) + ' of ' + count());
    updateTelemetry();
    $('previous').disabled = !ready || frame === 0;
    $('next').disabled = !ready || frame === count() - 1;
  }
  function setMode(name) {
    mode = name;
    stage.dataset.channel = name;
    chart();
    channelButtons.forEach(b => b.setAttribute('aria-pressed', b.dataset.channel === name));
    const variantView = name === 'baffle' && current.comparison;
    $('wipe').hidden = !(name === 'compare' || variantView) || !ready;
    $('badge-a').textContent = variantView ? current.comparison.left : 'Beauty';
    $('badge-b').textContent = variantView ? current.comparison.right : current.diagnostic;
    $('legend').hidden = !ready || (name !== 'diagnostic' && name !== 'compare') ||
        current.diagnostic.toLowerCase() !== 'thermal';
  }
  channelButtons.forEach(b => b.onclick = () => setMode(b.dataset.channel));
  $('split').oninput = () => stage.style.setProperty('--wipe', $('split').value + '%');
  function stop() {
    playSerial++;
    running = false;
    media.forEach(v => v.pause());
    cancelAnimationFrame(raf);
    raf = 0;
    updateControls();
  }
  function seek(index) {
    if (!ready) return;
    stop();
    index = Math.max(0, Math.min(count() - 1, Math.round(index)));
    // Seek within the requested frame. This avoids decoding the preceding
    // frame at a timestamp lying exactly on an MP4 timescale boundary.
    const t = (index + .24) / fps();
    for (const v of media) v.currentTime = Math.min(t, v.duration - .001);
    displayFrame(index);
  }
  function tick() {
    if (!running) return;
    displayFrame(Math.floor(beauty.currentTime * fps() + .0001));
    for (let i = 1; i < media.length; i++) {
      const field = media[i];
      if (!field.seeking && Math.abs(beauty.currentTime - field.currentTime) > 1.25 / fps()) {
        field.currentTime = Math.min(beauty.currentTime, field.duration - .001);
      }
    }
    raf = requestAnimationFrame(tick);
  }
  async function playPause() {
    if (!ready) return;
    if (running) {
      seek(frame);
      return;
    }
    if (frame >= count() - 1) seek(0);
    notice('');
    running = true;
    const serial = ++playSerial;
    updateControls();
    try {
      await Promise.all(media.map(v => v.play()));
      if (serial !== playSerial || !running) return;
      tick();
    } catch (e) {
      if (serial !== playSerial) return;
      stop();
      notice('Playback could not start. Press Play to retry.');
    }
  }
  $('play').onclick = playPause;
  $('previous').onclick = () => seek(frame - 1);
  $('next').onclick = () => seek(frame + 1);
  timeline.oninput = () => seek(Number(timeline.value));
  beauty.addEventListener('ended', () => {
    if (running) seek(count() - 1);
  });
  function metadata() {
    if (!current || !media.every((v, i) => v.currentSrc === expected[i] && v.readyState >= 1)) return;
    // Some mobile browsers defer first-frame decoding until a play gesture.
    ready = true;
    stage.dataset.ready = String(media.every(v => v.readyState >= 2));
    updateControls();
    setMode(mode);
    notice('');
  }
  for (const v of allMedia) {
    v.addEventListener('loadedmetadata', metadata);
    v.addEventListener('loadeddata', metadata);
    v.addEventListener('canplay', metadata);
    v.addEventListener('error', () => {
      if (!current || !v.error || !expected.includes(v.currentSrc)) return;
      ready = false;
      stop();
      stage.dataset.ready = 'false';
      setMode('beauty');
      notice('Video decoding is unavailable in this browser. Showing the saved capture still.');
    });
  }
  function setFacts(c, measures) {
    const ul = $('facts');
    ul.replaceChildren();
    const rate = c.fpsNumerator / c.fpsDenominator;
    const facts = [
      ['Capture', c.width + ' × ' + c.height],
      ['Timeline', c.frames + ' frames · ' + Number(rate.toFixed(3)) + ' fps'],
      ...Object.entries(measures || {})
    ];
    for (const [key, value] of facts) {
      const row = document.createElement('div'), label = document.createElement('dt'),
            answer = document.createElement('dd');
      label.textContent = key;
      answer.textContent = String(value);
      row.append(label, answer);
      ul.append(row);
    }
  }
  function load(index) {
    if (!scenes[index]) return;
    current = scenes[index];
    ready = false;
    frame = 0;
    stop();
    setMode('beauty');
    $('story-title').textContent = current.title;
    $('story').textContent = current.story;
    $('observation').textContent = current.observation +
        (current.comparison
             ? ' The baffle test compares the installed and withdrawn deflector at matching times.'
             : '');
    $('solver-note').textContent = experimentData.solverNote;
    $('diagnostic-label').textContent = current.diagnostic;
    $('badge-b').textContent = current.diagnostic;
    diagnostic.setAttribute('aria-label', current.diagnostic + ' capture');
    $('still').src = current.posterSrc;
    $('still').alt = current.title + ', simulation reference still';
    stage.dataset.ready = 'false';
    stage.style.setProperty('--ratio', current.capture.width + ' / ' + current.capture.height);
    $('split').value = '55';
    stage.style.setProperty('--wipe', '55%');
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', i === index));
    setFacts(current.capture, current.metrics);
    timeline.max = String(count() - 1);
    displayFrame(0);
    expected = [current.beautySrc, current.diagnosticSrc];
    media = [beauty, diagnostic];
    $('baffle-label').hidden = !current.comparison;
    if (current.comparison) {
      media.push(variant);
      expected.push(current.comparison.src);
      $('baffle-label').textContent = current.comparison.label;
    } else {
      variant.removeAttribute('src');
      variant.load();
    }
    notice('');
    for (let i = 0; i < media.length; i++) {
      const v = media[i];
      v.muted = true;
      v.src = expected[i];
      v.load();
    }
    if (!beauty.canPlayType('video/mp4; codecs="avc1.42E01E"'))
      notice('H.264 playback is unavailable in this browser. Showing the saved capture still.');
  }
  $('fullscreen').hidden = !$('player').requestFullscreen;
  $('fullscreen').onclick = async () => {
    try {
      if (document.fullscreenElement)
        await document.exitFullscreen();
      else
        await $('player').requestFullscreen();
    } catch {
      notice('Fullscreen is unavailable in this window.');
    }
  };
  document.addEventListener('fullscreenchange', () => {
    const label = document.fullscreenElement ? 'Exit fullscreen' : 'Enter fullscreen';
    $('fullscreen').setAttribute('aria-label', label);
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && running) seek(frame);
  });
  document.addEventListener('keydown', e => {
    if (!ready || e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName))
      return;
    if (e.key === ' ' && e.target.tagName !== 'BUTTON') {
      e.preventDefault();
      playPause();
    }
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      seek(frame + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 10 : 1));
    }
  });
  load(0);
})();
