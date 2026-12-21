(() => {
  const dialog = document.querySelector('#lightbox');
  const stage = dialog.querySelector('.light-stage');
  const image = dialog.querySelector('img');
  const minus = dialog.querySelector('[data-zoom="-1"]');
  const plus = dialog.querySelector('[data-zoom="1"]');
  let zoom = 1;
  function sizeImage() {
    if (!image.naturalWidth || !dialog.open) return;
    const fit = Math.min(stage.clientWidth / image.naturalWidth, stage.clientHeight / image.naturalHeight);
    image.style.width = (image.naturalWidth * fit * zoom) + 'px';
    image.style.marginTop = Math.max(0, (stage.clientHeight - image.naturalHeight * fit * zoom) / 2) + 'px';
    minus.disabled = zoom <= 1;
    plus.disabled = zoom >= 6;
  }
  function changeZoom(direction, x, y) {
    const bounds = image.getBoundingClientRect();
    const anchorX = (x - bounds.left) / bounds.width;
    const anchorY = (y - bounds.top) / bounds.height;
    zoom = Math.min(6, Math.max(1, zoom * (direction > 0 ? 1.4 : 1 / 1.4)));
    sizeImage();
    const resized = image.getBoundingClientRect();
    stage.scrollLeft += resized.left + anchorX * resized.width - x;
    stage.scrollTop += resized.top + anchorY * resized.height - y;
  }
  document.querySelectorAll('.figure-open').forEach(button => button.addEventListener('click', () => {
    const source = button.querySelector('img');
    image.alt = source.alt;
    dialog.querySelector('#light-title').textContent = source.alt;
    image.src = source.currentSrc || source.src;
    zoom = 1;
    dialog.showModal();
    sizeImage();
    stage.scrollTo(0, 0);
    dialog.querySelector('#close-view').focus();
  }));
  image.addEventListener('load', sizeImage);
  dialog.querySelector('#close-view').addEventListener('click', () => dialog.close());
  for (const control of [minus, plus]) {
    control.addEventListener('click', () => {
      const rect = stage.getBoundingClientRect();
      changeZoom(Number(control.dataset.zoom), rect.left + rect.width / 2, rect.top + rect.height / 2);
    });
  }
  stage.addEventListener('wheel', event => {
    if (!event.deltaY) return;
    event.preventDefault();
    changeZoom(-event.deltaY, event.clientX, event.clientY);
  }, {passive: false});
  let drag;
  stage.addEventListener('pointerdown', event => {
    if (zoom <= 1 || event.pointerType !== 'mouse' || event.button !== 0) return;
    event.preventDefault();
    stage.setPointerCapture(event.pointerId);
    drag = {x: event.clientX, y: event.clientY, left: stage.scrollLeft, top: stage.scrollTop};
  });
  stage.addEventListener('pointermove', event => {
    if (drag) stage.scrollTo(drag.left + drag.x - event.clientX, drag.top + drag.y - event.clientY);
  });
  stage.addEventListener('lostpointercapture', () => { drag = null; });
  window.addEventListener('resize', sizeImage);

  const copy = document.querySelector('#copy-citation');
  const copyLabel = copy.querySelector('[aria-live]');
  let restore;
  copy.addEventListener('click', async () => {
    const code = document.querySelector('#citation code');
    try {
      await navigator.clipboard.writeText(code.textContent);
    } catch {
      const selection = window.getSelection();
      selection.selectAllChildren(code);
      if (!document.execCommand('copy')) return;
      selection.removeAllRanges();
    }
    copyLabel.textContent = 'Copied!';
    copy.classList.add('is-copied');
    clearTimeout(restore);
    restore = setTimeout(() => {
      copyLabel.textContent = 'Copy BibTeX';
      copy.classList.remove('is-copied');
    }, 1600);
  });
})();

const labelName = name => name.replace(' (ours)', '').replace('OpenVLA-OFTm', 'OpenVLA-OFTₘ');

const bySuite = {
  libero: [
    {"name": "OpenVLA", "ref": "CoRL 24", "pt": "Yes", "params": "7.5", "vram": "15.1", "latency": "140.1", "category": "large", "dimensions": ["84.7", "88.4", "79.2", "53.7"], "avg": "76.5"},
    {"name": "OpenVLA-OFT", "ref": "RSS 25", "pt": "Yes", "params": "7.7", "vram": "15.8", "latency": "101.2", "category": "large", "dimensions": ["97.6", "98.4", "97.9", "94.5"], "avg": "97.1"},
    {"name": "π0.5", "ref": "CoRL 25", "pt": "Yes", "params": "3.4", "vram": "24.1", "latency": "61.1", "category": "large", "dimensions": ["98.8", "98.2", "98.0", "92.4"], "avg": "96.9"},
    {"name": "UniVLA", "ref": "RSS 25", "pt": "Yes", "params": "7.6", "vram": "15.3", "latency": "98.4", "category": "large", "dimensions": ["96.5", "96.8", "95.6", "92.0"], "avg": "95.2"},
    {"name": "CogVLA", "ref": "NeurIPS 25", "pt": "Yes", "params": "8.5", "vram": "18.2", "latency": "65.9", "category": "large", "dimensions": ["98.6", "98.8", "96.6", "95.4"], "avg": "97.4"},
    {"name": "Spatial Forcing", "ref": "ICLR 26", "pt": "Yes", "params": "7.7", "vram": "16.1", "latency": "95.5", "category": "large", "dimensions": ["99.4", "99.6", "98.8", "96.0"], "avg": "98.5"},
    {"name": "VLA-0", "ref": "arXiv 25", "pt": "No", "params": "3.8", "vram": "8.2", "latency": "1777.1", "category": "large-no-pt", "dimensions": ["97.0", "97.8", "96.2", "87.6"], "avg": "94.7"},
    {"name": "PointmapVLA", "ref": "Report 26", "pt": "Yes", "params": "6.1", "vram": "11.6", "latency": "95.7", "category": "large", "dimensions": ["99.4", "99.5", "99.3", "97.9"], "avg": "99.0"},
    {"name": "Flex-π∗", "ref": "arXiv 26", "pt": "Yes", "params": "6.0", "vram": "24.7", "latency": "590.7", "category": "large", "dimensions": ["99.2", "99.8", "99.0", "98.6"], "avg": "99.2"},
    {"name": "TurboVLA", "ref": "arXiv 26", "pt": "No", "params": "0.2", "vram": "1.0", "latency": "12.0", "category": "light", "dimensions": ["97.0", "100.0", "98.2", "95.2"], "avg": "97.6"},
    {"name": "SmolVLA", "ref": "arXiv 25", "pt": "No", "params": "0.5", "vram": "1.5", "latency": "83.5", "category": "light", "dimensions": ["90.0", "96.0", "92.0", "71.0"], "avg": "87.3"},
    {"name": "DreamVLA", "ref": "NeurIPS 25", "pt": "Yes", "params": "0.7", "vram": "5.7", "latency": "37.2", "category": "light", "dimensions": ["97.5", "94.0", "89.5", "89.5"], "avg": "92.6"},
    {"name": "Evo-Depth", "ref": "NeurIPS 26", "pt": "No", "params": "0.9", "vram": "3.4", "latency": "170.2", "category": "light", "dimensions": ["95.6", "99.2", "95.6", "91.3"], "avg": "95.4"},
    {"name": "X-VLA", "ref": "ICLR 26", "pt": "Yes", "params": "0.9", "vram": "4.2", "latency": "78.4", "category": "light", "dimensions": ["98.2", "98.6", "97.8", "97.6"], "avg": "98.1"},
    {"name": "VLA-Adapter-Pro", "ref": "AAAI 26", "pt": "No", "params": "1.5", "vram": "5.4", "latency": "43.2", "category": "light", "dimensions": ["99.6", "99.6", "98.2", "96.4"], "avg": "98.5"},
    {"name": "GraSLA (ours)", "ref": null, "pt": "No", "params": "0.29", "vram": "3.1", "latency": "39.5", "category": "ours", "dimensions": ["99.6", "99.0", "99.8", "98.8"], "avg": "99.3"},
  ],
  plus: [
    {"name": "OpenVLA", "ref": "CoRL 24", "pt": "Yes", "params": "7.54", "vram": "15.1", "latency": "140.1", "category": "large", "dimensions": ["0.8", "3.5", "23.0", "8.1", "34.8", "15.2", "28.5"], "avg": "15.6"},
    {"name": "OpenVLA-OFTm", "ref": "RSS 25", "pt": "Yes", "params": "7.7", "vram": null, "latency": null, "category": "large", "dimensions": ["55.6", "21.7", "81.0", "92.7", "91.0", "78.6", "68.7"], "avg": "67.9"},
    {"name": "UniVLA", "ref": "RSS 25", "pt": "Yes", "params": "7.6", "vram": "15.3", "latency": "98.4", "category": "large", "dimensions": ["1.8", "46.2", "69.6", "69.0", "81.0", "21.2", "31.9"], "avg": "42.9"},
    {"name": "π0", "ref": "RSS 25", "pt": "Yes", "params": "3.2", "vram": null, "latency": null, "category": "large", "dimensions": ["13.8", "6.0", "58.8", "85.0", "81.4", "79.0", "68.9"], "avg": "53.6"},
    {"name": "π0-FAST", "ref": "RSS 25", "pt": "Yes", "params": "3.0", "vram": null, "latency": null, "category": "large", "dimensions": ["65.1", "21.6", "61.0", "73.2", "73.2", "74.4", "68.8"], "avg": "61.6"},
    {"name": "MemoryVLA (joint)", "ref": "ICLR 26", "pt": "Yes", "params": "8.38", "vram": null, "latency": null, "category": "large", "dimensions": ["42.7", "44.9", "84.4", "92.8", "95.0", "62.1", "84.7"], "avg": "70.2"},
    {"name": "MVUCF (N1.6)", "ref": "arXiv 26", "pt": "Yes", "params": "3.29", "vram": null, "latency": null, "category": "large", "dimensions": ["24.1", "54.1", "72.9", "95.1", "91.8", "61.3", "74.9"], "avg": "65.2"},
    {"name": "GR00T-N1.6", "ref": "Report 25", "pt": "Yes", "params": "3.29", "vram": null, "latency": null, "category": "large", "dimensions": ["20.9", "40.2", "35.0", "65.4", "76.3", "27.8", "51.3"], "avg": "42.8"},
    {"name": "NORA", "ref": "arXiv 25", "pt": "Yes", "params": "3.76", "vram": null, "latency": null, "category": "large", "dimensions": ["2.2", "37.0", "65.1", "45.7", "58.6", "12.8", "62.1"], "avg": "39.0"},
    {"name": "WorldVLA", "ref": "arXiv 25", "pt": "No", "params": "7.08", "vram": null, "latency": null, "category": "large-no-pt", "dimensions": ["0.1", "27.9", "41.6", "43.7", "17.1", "10.9", "38.0"], "avg": "25.0"},
    {"name": "DreamVLA", "ref": "NeurIPS 25", "pt": "Yes", "params": "0.7", "vram": "5.7", "latency": "37.2", "category": "light", "dimensions": ["65.0", "40.8", "63.5", "85.7", "82.6", "84.9", "74.0"], "avg": "69.9"},
    {"name": "Evo-1", "ref": "CVPR 26", "pt": "No", "params": "0.77", "vram": null, "latency": null, "category": "light", "dimensions": ["44.78", "49.42", "62.91", "83.27", "85.32", "70.21", "62.82"], "avg": "63.81"},
    {"name": "X-VLA", "ref": "ICLR 26", "pt": "Yes", "params": "0.88", "vram": "4.2", "latency": "78.4", "category": "light", "dimensions": ["22.2", "87.8", "73.1", "88.2", "95.3", "61.8", "70.7"], "avg": "69.7"},
    {"name": "TLC-DiT", "ref": "arXiv 26", "pt": "No", "params": "0.29", "vram": null, "latency": null, "category": "light", "dimensions": ["48.78", "37.35", "73.52", "68.65", "58.55", "50.97", "67.02"], "avg": "57.24"},
    {"name": "Multitask DiT", "ref": "arXiv 26", "pt": "No", "params": "0.25", "vram": null, "latency": null, "category": "light", "dimensions": ["42.71", "34.65", "72.54", "68.13", "52.88", "46.41", "65.44"], "avg": "54.07"},
    {"name": "GraSLA (ours)", "ref": null, "pt": "No", "params": "0.29", "vram": "3.1", "latency": "39.5", "category": "ours", "dimensions": ["81.6", "49.9", "69.3", "79.1", "77.4", "86.4", "74.2"], "avg": "73.7"},
  ],
  pro: [
    {"name": "OpenVLA", "ref": "CoRL 24", "pt": "Yes", "params": "7.54", "vram": "15.1", "latency": "140.1", "category": "large", "dimensions": ["93.00", "0.00", "97.25", "0.00"], "avg": "47.56"},
    {"name": "π0", "ref": "RSS 25", "pt": "Yes", "params": "3.20", "vram": null, "latency": null, "category": "large", "dimensions": ["90.50", "0.00", "90.50", "0.00"], "avg": "45.25"},
    {"name": "π0.5", "ref": "CoRL 25", "pt": "Yes", "params": "3.35", "vram": "24.1", "latency": "61.1", "category": "large", "dimensions": ["96.00", "20.75", "95.75", "0.75"], "avg": "53.31"},
    {"name": "MolmoAct", "ref": "CoRL 25", "pt": "Yes", "params": "8.12", "vram": null, "latency": null, "category": "large", "dimensions": ["76.00", "1.50", "85.75", "1.50"], "avg": "41.19"},
    {"name": "NORA", "ref": "arXiv 25", "pt": "Yes", "params": "3.76", "vram": null, "latency": null, "category": "large", "dimensions": ["70.50", "0.00", "86.25", "0.00"], "avg": "39.19"},
    {"name": "GR00T-N1.7", "ref": "Report 26", "pt": "Yes", "params": "3.00", "vram": null, "latency": null, "category": "large", "dimensions": ["77.40", "0.90", "92.15", "20.15"], "avg": "47.65"},
    {"name": "CLAP-4B (masking)", "ref": "CoRL 26", "pt": "No", "params": "4.66", "vram": null, "latency": null, "category": "large-no-pt", "dimensions": ["70.00", "2.60", "82.75", "24.00"], "avg": "44.84"},
    {"name": "JEPA-WAM", "ref": "arXiv 26", "pt": "No", "params": "1.35", "vram": null, "latency": null, "category": "large-no-pt", "dimensions": ["68.20", "0.05", "81.50", "20.55"], "avg": "42.58"},
    {"name": "Fast-WAM", "ref": "NeurIPS 26", "pt": "No", "params": "12.40", "vram": null, "latency": null, "category": "large-no-pt", "dimensions": ["72.30", "0.25", "82.05", "14.90"], "avg": "42.38"},
    {"name": "VLA-JEPA", "ref": "ECCV 26", "pt": "Yes", "params": "2.80", "vram": null, "latency": null, "category": "large", "dimensions": ["79.35", "3.95", "95.50", "20.65"], "avg": "49.86"},
    {"name": "X-VLA", "ref": "ICLR 26", "pt": "Yes", "params": "0.88", "vram": "4.2", "latency": "78.4", "category": "light", "dimensions": ["79.00", "0.75", "96.75", "6.75"], "avg": "45.81"},
    {"name": "SmolVLA", "ref": "arXiv 25", "pt": "Yes", "params": "0.45", "vram": null, "latency": null, "category": "light", "dimensions": ["47.30", "0.00", "22.10", "13.90"], "avg": "20.83"},
    {"name": "SimVLA", "ref": "arXiv 26", "pt": "No", "params": "0.81", "vram": null, "latency": null, "category": "light", "dimensions": ["81.50", "8.25", "98.75", "6.00"], "avg": "48.63"},
    {"name": "SUREFlow", "ref": "IROS 26", "pt": "No", "params": "0.179", "vram": null, "latency": null, "category": "light", "dimensions": ["68.50", "0.00", "87.75", "0.00"], "avg": "39.06"},
    {"name": "VLA-0-0.8B", "ref": "arXiv 25", "pt": "No", "params": "0.87", "vram": null, "latency": null, "category": "light", "dimensions": ["54.25", "2.35", "62.15", "19.30"], "avg": "34.51"},
    {"name": "GraSLA (ours)", "ref": null, "pt": "No", "params": "0.29", "vram": "3.1", "latency": "39.5", "category": "ours", "dimensions": ["80.55", "12.65", "96.15", "23.95"], "avg": "53.33"},
  ],
};

const modelColors = {
  "GraSLA (ours)": "#c12f32",
  "OpenVLA": "#24b224",
  "X-VLA": "#3838d6",
  "DreamVLA": "#2496b2",
  "NORA": "#cf72bc",
  "SmolVLA": "#766e28",
  "UniVLA": "#673741",
  "π0": "#245db2",
  "π0.5": "#24b287",
  "CLAP-4B (masking)": "#375d67",
  "CogVLA": "#d638c6",
  "Evo-1": "#b2a424",
  "Evo-Depth": "#a184bd",
  "Fast-WAM": "#bd8a84",
  "Flex-π∗": "#b2246b",
  "GR00T-N1.6": "#376737",
  "GR00T-N1.7": "#d68738",
  "JEPA-WAM": "#6e1b83",
  "MVUCF (N1.6)": "#a06b37",
  "MemoryVLA (joint)": "#cf727c",
  "MolmoAct": "#72a1cf",
  "Multitask DiT": "#9624b2",
  "OpenVLA-OFT": "#284776",
  "OpenVLA-OFTm": "#831b64",
  "PointmapVLA": "#df8862",
  "SUREFlow": "#673762",
  "SimVLA": "#763828",
  "Spatial Forcing": "#626fdf",
  "TLC-DiT": "#8eab63",
  "TurboVLA": "#287628",
  "VLA-0": "#376754",
  "VLA-0-0.8B": "#76a037",
  "VLA-Adapter-Pro": "#3887d6",
  "VLA-JEPA": "#9462df",
  "WorldVLA": "#63ab96",
  "π0-FAST": "#788085"
};

const chartReducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

function replayBars(grid) {
  grid.classList.remove('bars-ready');
  if (chartReducedMotion.matches) {
    grid.classList.add('bars-ready');
    return;
  }
  void grid.offsetWidth;
  requestAnimationFrame(() => grid.classList.add('bars-ready'));
}

function modelLabel(model) {
  return labelName(model.name);
}

function modelLegend(node, highlight) {
  node.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    const selected = button.getAttribute('aria-pressed') === 'false' ? button.dataset.model : null;
    for (const item of node.children) item.setAttribute('aria-pressed', String(item.dataset.model === selected));
    highlight(selected);
  });
  return models => {
    node.innerHTML = models.map(model =>
      `<button type="button" aria-pressed="false" data-model="${model.name}" style="--series:${modelColors[model.name]}">${modelLabel(model)}</button>`).join('');
    highlight(null);
  };
}

(() => {
  const metrics = {
    libero: ['Spatial', 'Object', 'Goal', 'Long', 'Average'],
    plus: ['Camera', 'Robot', 'Language', 'Light', 'Background', 'Noise', 'Layout', 'Overall'],
    pro: ['Object', 'Position', 'Semantic', 'Task', 'Average']
  };
  const view = document.querySelector('#bench-view');
  const charts = document.querySelector('.score-plots');
  const renderLegend = modelLegend(document.querySelector('.score-comparison .score-legend'), selected => {
    for (const bar of charts.querySelectorAll('.score-row')) {
      bar.classList.toggle('dimmed', selected !== null && bar.dataset.model !== selected);
    }
  });

  function render() {
    const benchmark = view.value;
    const models = [...bySuite[benchmark]].sort((a,b) => Number(b.avg) - Number(a.avg));
    renderLegend(models);
    charts.dataset.benchmark = benchmark;
    charts.innerHTML = metrics[benchmark].map((metric,j) => {
      const bars = models.map((model, i) => {
        const overall = j === model.dimensions.length;
        const value = overall ? model.avg : model.dimensions[j];
        const score = overall && benchmark === 'libero' && model.category === 'ours' ? Number(value).toFixed(2) : value;
        const label = `${modelLabel(model)} · ${score}%`;
        return `<div class="score-row" data-model="${model.name}" role="img" title="${label}" aria-label="${label}" style="--row:${i};--series:${modelColors[model.name]};--score:${score}%"><i></i><span>${score}%</span></div>`;
      }).join('');
      return `<figure><figcaption>${metric}</figcaption>${bars}</figure>`;
    }).join('');
    replayBars(charts);
  }

  view.addEventListener('change', render);
  render();
})();

(() => {
  const section = document.querySelector('#results');
  const suites = {
    libero: { label: 'LIBERO Avg.', low: 73, high: 101, ticks: [75, 80, 85, 90, 95, 100] },
    plus:   { label: 'LIBERO+ Overall', low: 10, high: 80, ticks: [10, 20, 30, 40, 50, 60, 70, 80] },
    pro:    { label: 'LIBERO-Pro Avg.', low: 15, high: 56, ticks: [20, 30, 40, 50] }
  };
  const svg = section.querySelector('.bench-svg');
  function element(tag, attrs, parent, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text !== undefined) el.textContent = text;
    parent.append(el);
    return el;
  }
  const axes = element('g', { 'aria-hidden': true }, svg);
  const frontier = element('polyline', { class: 'frontier', 'aria-label': 'Pareto frontier' }, svg);
  const frontierMotion = element('animate', { attributeName: 'points', begin: 'indefinite', dur: '.32s', calcMode: 'spline', keyTimes: '0;1', keySplines: '.22 1 .36 1' }, frontier);
  chartReducedMotion.addEventListener('change', () => {
    if (chartReducedMotion.matches) {
      frontierMotion.endElement();
      frontier.getAnimations().forEach(animation => animation.cancel());
    }
  });
  const marks = element('g', {}, svg);
  const tip = section.querySelector('.plot-tip');
  const cycle = tip.querySelector('button');
  const area = section.querySelector('.bench-plot-area');
  const suiteSelect = section.querySelector('#score-axis');
  const scales = {
    params: { low: 0.15, high: 16, ticks: [0.2, 0.5, 1, 2, 5, 10], label: 'Parameters (B)' },
    latency: { low: 9, high: 2300, ticks: [10, 30, 100, 300, 1000, 2000], label: 'Inference Latency (ms)' },
    vram: { low: 0.8, high: 30, ticks: [1, 2, 5, 10, 20], label: 'VRAM (GiB)' }
  };
  let metric = 'params';
  let points = [];
  const renderLegend = modelLegend(section.querySelector('.scatter-legend'), selected => {
    for (const p of points) p.mark.classList.toggle('dimmed', selected !== null && p.name !== selected);
  });
  let nearby = [];
  let active;
  function dismiss() {
    tip.hidden = true;
    active?.mark.removeAttribute('data-active');
    active = null;
  }
  function fields(p) {
    return [['Reference', p.ref], ['Parameters', p.params + ' B'], ['VRAM', p.vram && p.vram + ' GiB'],
            ['Latency', p.latency && p.latency + ' ms'], [suites[suiteSelect.value].label, p.avg + '%']].filter(([,v]) => v);
  }
  function inspect(p, cluster) {
    dismiss();
    active = p;
    nearby = cluster || points.filter(q => Math.hypot(q.x - p.x, q.y - p.y) < 14);
    p.mark.setAttribute('data-active', '');
    cycle.hidden = nearby.length < 2;
    cycle.textContent = (nearby.indexOf(p) + 1) + ' / ' + nearby.length + ' ›';
    tip.querySelector('strong').textContent = labelName(p.name);
    const dl = tip.querySelector('dl');
    dl.replaceChildren();
    for (const [key, value] of fields(p)) {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = key;
      dd.textContent = value;
      dl.append(dt, dd);
    }
    tip.hidden = false;
    const left = p.x + tip.offsetWidth + 14 < area.clientWidth ? p.x + 10 : p.x - tip.offsetWidth - 10;
    const top = p.y + tip.offsetHeight + 12 < area.clientHeight ? p.y + 7 : p.y - tip.offsetHeight - 7;
    tip.style.left = Math.max(3, Math.min(left, area.clientWidth - tip.offsetWidth - 3)) + 'px';
    tip.style.top = Math.max(2, top) + 'px';
  }
  cycle.addEventListener('click', () => inspect(nearby[(nearby.indexOf(active) + 1) % nearby.length], nearby));
  area.addEventListener('pointerleave', dismiss);
  area.addEventListener('focusout', e => { if (!area.contains(e.relatedTarget)) dismiss(); });
  area.addEventListener('keydown', e => { if (e.key === 'Escape') dismiss(); });
  document.addEventListener('pointerdown', e => { if (!area.contains(e.target)) dismiss(); });

  function updatePlot() {
    renderLegend(points.filter(p => p[metric]).sort((a,b) => Number(b.avg) - Number(a.avg)));
    draw();
  }

  function selectSuite() {
    marks.replaceChildren();
    const label = suites[suiteSelect.value].label;
    section.querySelector('.bench-y-label').textContent = label + ' Success Rate (%)';
    points = bySuite[suiteSelect.value].map(model => {
      const mark = element('g', { class: model.category, 'data-point': model.name, style: '--series:' + modelColors[model.name], role: 'button', tabindex: 0,
        'aria-label': [labelName(model.name), ...fields(model).map(([key,value]) => key + ' ' + value)].join(', ') }, marks);
      const p = {...model, mark};
      element('circle', { class: 'hit-zone', r: 10 }, mark);
      element('circle', { class: 'point-ring', r: model.category === 'ours' ? 11 : 8 }, mark);
      if (model.category === 'ours') {
        element('circle', { class: 'pulse-ring', r: 9, 'aria-hidden': true }, mark);
        element('path', { class: 'symbol', d: 'M0,-9 2.6,-3.5 8.7,-2.8 4.2,1.5 5.5,7.9 0,4.6 -5.5,7.9 -4.2,1.5 -8.7,-2.8 -2.6,-3.5Z' }, mark);
      } else if (model.category === 'large-no-pt') {
        element('path', { class: 'symbol', d: 'M0,-5.4 5.2,4.3 -5.2,4.3Z' }, mark);
      } else if (model.category === 'light') {
        element('rect', { class: 'symbol', x: -4.3, y: -4.3, width: 8.6, height: 8.6, rx: 1 }, mark);
      } else {
        element('circle', { class: 'symbol', r: 4.8 }, mark);
      }
      for (const event of ['pointerenter','focus','click']) mark.addEventListener(event, () => inspect(p));
      mark.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); inspect(p); }
      });
      return p;
    });
    updatePlot();
  }

  const labelled = ['GraSLA (ours)', 'OpenVLA', 'DreamVLA', 'π0.5', 'X-VLA', 'MemoryVLA (joint)', 'PointmapVLA', 'SUREFlow', 'Multitask DiT', 'TurboVLA'];
  function drawLabels(visible, left, right, top, bottom) {
    const occupied = visible.map(p => [p.x-5, p.y-5, p.x+5, p.y+5]);
    for (const name of labelled) {
      const p = visible.find(q => q.name === name);
      if (!p) continue;
      const text = element('text', { class: 'bench-point-label' }, p.mark, labelName(name));
      const width = text.getComputedTextLength();
      const offsets = [[9,-5], [-width-9,-5], [9,12], [-width-9,12], [-width/2,-10], [-width/2,20]];
      const best = offsets.find(([dx,dy]) => {
        const x = p.x+dx, y = p.y+dy;
        const box = [x-1, y-11, x+width+1, y+3];
        if (box[0] < left || box[2] > right || box[1] < top-9 || box[3] > bottom) return false;
        if (occupied.some(b => b[0] < box[2] && b[2] > box[0] && b[1] < box[3] && b[3] > box[1])) return false;
        occupied.push(box);
        return true;
      });
      if (best) {
        text.setAttribute('x', best[0]);
        text.setAttribute('y', best[1]);
      } else text.remove();
    }
  }
  function draw() {
    dismiss();
    marks.querySelectorAll('.bench-point-label').forEach(label => label.remove());
    const width = svg.clientWidth, height = svg.clientHeight;
    if (!width || !height) return;
    const left = 32, right = width-18, top = 16, bottom = height-25;
    const sx = scales[metric], sy = suites[suiteSelect.value];
    const x = n => left + Math.log(n/sx.low) / Math.log(sx.high/sx.low) * (right-left);
    const y = n => bottom - (n-sy.low) / (sy.high-sy.low) * (bottom-top);
    svg.setAttribute('viewBox', [0,0,width,height].join(' '));
    axes.replaceChildren();
    for (const v of sy.ticks) {
      element('line', { x1:left, x2:right, y1:y(v), y2:y(v), class:'grid-line' }, axes);
      element('text', { x:left-7, y:y(v)+3, 'text-anchor':'end', class:'axis-tick' }, axes, v);
    }
    element('line', { x1:left, x2:right, y1:bottom, y2:bottom, class:'axis-line' }, axes);
    for (const v of sx.ticks) {
      element('line', { x1:x(v), x2:x(v), y1:bottom, y2:bottom+4, class:'axis-line' }, axes);
      element('text', { x:x(v), y:bottom+17, 'text-anchor':'middle', class:'axis-tick' }, axes, v);
    }
    const visible = points.filter(p => p[metric]);
    for (const p of points) {
      p.x = x(Number(p[metric]));
      p.y = y(Number(p.avg));
      p.mark.style.display = p[metric] ? '' : 'none';
      if (p[metric]) p.mark.style.transform = 'translate(' + p.x + 'px,' + p.y + 'px)';
    }
    const edge = [];
    for (const p of [...visible].sort((a,b) => a.x-b.x || b.avg-a.avg)) {
      if (!edge.length || +p.avg > +edge.at(-1).avg) edge.push(p);
    }
    const previous = Array.from(frontier.animatedPoints, p => p.x + ',' + p.y);
    const next = edge.map(p => p.x + ',' + p.y);
    const changed = frontier.getAttribute('points') !== next.join(' ');
    frontier.setAttribute('points', next.join(' '));
    if (changed && previous.length && !chartReducedMotion.matches) {
      const count = Math.max(previous.length, next.length);
      const pad = path => path.concat(Array(count - path.length).fill(path.at(-1))).join(' ');
      frontierMotion.setAttribute('from', pad(previous));
      frontierMotion.setAttribute('to', pad(next));
      frontierMotion.beginElement();
      frontier.animate([{ opacity: .2 }, { opacity: .65 }], 320);
    }
    drawLabels(visible,left,right,top,bottom);
    section.querySelector('.bench-x-label').textContent = sx.label;
    svg.setAttribute('aria-label', sy.label + ' success rate versus ' + sx.label);
  }
  const metricButtons = [...section.querySelectorAll('[data-metric]')];
  for (const button of metricButtons) {
    button.addEventListener('click', () => {
      metric = button.dataset.metric;
      metricButtons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
      updatePlot();
    });
  }
  suiteSelect.addEventListener('change', selectSuite);
  selectSuite();
  new ResizeObserver(draw).observe(svg);
  document.fonts.ready.then(draw);
})();

(() => {
  const scores = [
    [
      ["99.6 99.0 99.8 98.8 99.3", "86.6 99.6 90.6 59.8 84.15", "87.0 99.8 10.2 78.0 68.75", "97.4 99.6 98.4 97.0 98.10", "98.4 100.0 99.2 92.6 97.55", "97.0 99.4 99.2 90.6 96.55"],
      ["81.6 49.9 69.3 79.1 77.4 86.4 74.2 73.7", "62.4 32.3 23.3 60.1 58.8 64.3 47.9 49.2", "64.2 32.9 64.0 71.3 66.8 66.4 59.0 60.0", "83.7 46.5 66.6 79.6 77.0 85.4 71.3 72.5", "80.2 46.6 62.8 79.9 77.8 83.8 68.9 70.9", "78.5 50.7 63.3 77.3 75.1 83.2 66.4 70.3"],
      ["80.55 12.65 96.15 23.95 53.33", "54.75 0.00 52.75 11.50 29.75", "62.15 11.00 69.70 3.55 36.60", "79.05 7.75 95.90 21.25 50.99", "75.50 2.85 86.20 22.80 46.84", "72.30 7.15 83.65 23.35 46.61"],
    ],
    [
      ["99.6 99.0 99.8 98.8 99.3", "98.6 99.2 98.6 91.8 97.05", "98.6 100.0 99.6 95.6 98.45", "98.8 100.0 99.4 93.0 97.80", "98.4 100.0 99.4 89.6 96.85", "97.6 100.0 99.0 92.2 97.20", "98.2 100.0 99.2 97.8 98.80", "98.4 100.0 99.4 93.8 97.90"],
      ["81.6 49.9 69.3 79.1 77.4 86.4 74.2 73.7", "80.7 44.1 47.6 76.6 74.6 82.6 67.7 67.2", "86.0 38.7 73.8 86.5 81.1 87.8 72.6 74.6", "83.1 53.4 58.0 81.4 78.6 84.3 67.6 71.8", "77.5 51.4 60.2 77.0 76.6 82.7 67.3 69.9", "82.6 52.6 58.2 79.2 79.1 83.5 70.0 71.7", "82.9 42.9 61.3 78.1 78.3 84.5 66.6 70.1", "78.6 50.3 58.9 78.1 78.2 81.2 68.1 69.9"],
      ["80.55 12.65 96.15 23.95 53.33", "72.60 5.60 73.20 13.70 41.28", "83.50 7.35 91.05 14.15 49.01", "80.30 3.15 79.90 20.55 45.98", "70.40 6.35 78.45 16.40 42.90", "69.15 5.20 82.20 15.60 43.04", "77.90 2.70 84.80 20.20 46.40", "77.95 8.70 80.95 22.20 47.45"],
    ],
    [
      ["0.29 99.6 99.0 99.8 98.8 99.3", "0.29 97.2 100.0 99.6 94.4 97.80", "0.26 94.2 99.6 99.6 94.2 96.90", "0.26 93.2 100.0 98.8 85.6 94.40", "0.32 98.8 99.8 99.0 93.2 97.70", "0.33 97.8 100.0 98.0 96.0 97.95"],
      ["81.6 49.9 69.3 79.1 77.4 86.4 74.2 73.7", "81.2 45.8 60.6 80.4 76.7 84.8 68.5 70.7", "76.2 43.0 42.9 70.8 68.8 77.8 59.5 62.2", "74.4 39.2 42.1 72.8 63.6 77.5 56.3 60.4", "87.3 48.6 71.2 85.2 81.6 87.8 69.9 75.4", "84.0 45.0 68.8 79.9 80.3 87.0 70.4 73.2"],
      ["80.55 12.65 96.15 23.95 53.33", "68.55 7.70 85.70 17.40 44.84", "70.50 2.70 71.00 19.90 41.03", "65.45 1.70 65.20 17.75 37.53", "83.45 3.90 88.35 19.60 48.83", "82.15 3.05 85.80 22.45 48.36"],
    ],
    [
      ["98.8 100.0 99.2 97.4 98.85", "98.4 100.0 99.0 93.8 97.8", "99.6 99.0 99.8 98.8 99.3", "98.8 100.0 100.0 97.8 99.15"],
      ["82.4 44.5 69.3 80.0 75.6 84.6 70.6 72.1", "81.5 48.2 67.2 77.7 76.0 83.8 68.2 71.5", "81.6 49.9 69.3 79.1 77.4 86.4 74.2 73.7", "80.4 49.3 64.9 77.9 72.3 81.0 68.7 70.4"],
      ["78.45 3.85 90.35 21.05 48.43", "80.30 7.30 91.50 21.70 50.20", "80.55 12.65 96.15 23.95 53.33", "81.50 9.30 88.10 21.05 49.99"],
    ],
    [
      ["99.8 98.2 96.6 91.8 96.6", "99.2 99.8 99.2 94.6 98.2", "99.2 99.8 98.6 97.2 98.7", "99.6 99.0 99.8 98.8 99.3", "99.0 99.2 97.4 95.8 97.85"],
    ],
  ];
  const variants = [
    ['Full GraSLA', 'No spatial input', 'No language input', 'No grasp input', 'No gripper configuration', 'No local grasp features'],
    ['Full GraSLA', 'No SLG blocks', 'No spatial–language interaction', 'No grasp interaction', 'No language enhancement', 'No grasp feedback to scene', 'No grasp feedback to language', 'No grasp feedback to either'],
    ['GSNet · Utonia · BERT', 'EconomicGrasp', 'Sonata', 'Concerto', 'GTE-base', 'ModernBERT'],
    ['2 blocks', '4 blocks', '6 blocks', '8 blocks'],
    ['3 steps', '6 steps', '9 steps', '12 steps', '15 steps']
  ];
  const metrics = [
    ['Spatial', 'Object', 'Goal', 'Long', 'Average'],
    ['Camera', 'Robot', 'Language', 'Light', 'Background', 'Noise', 'Layout', 'Overall'],
    ['Object', 'Position', 'Semantic', 'Task', 'Overall']
  ];
  const benchmarks = ['LIBERO', 'LIBERO+', 'LIBERO-Pro'];
  const colors = ['#be3438', '#315c89', '#438778', '#b67d36', '#82628f', '#74844d', '#b16d84', '#647384'];
  const view = document.querySelector('#ab-view');
  const figures = document.querySelector('#ab-figures');
  const buttons = [...document.querySelectorAll('.ab-studies button')];
  let selected = 0;

  function plot(study, benchmark) {
    const labels = variants[study];
    const full = [0, 0, 0, 2, 3][study];
    const color = i => colors[i === full ? 0 : i < full ? i + 1 : i];
    const key = labels.map((label, i) =>
      `<span style="--series:${color(i)}">${label}</span>`).join('');
    const charts = [];
    function addChart(title, values, parameters = false, liberoAverage = false) {
      const unit = parameters ? ' B' : '%';
      const bars = values.map((value, i) => {
        const width = Number(value) * (parameters ? 250 : 1);
        const display = liberoAverage && i === full ? Number(value).toFixed(2) : value;
        const label = `${labels[i]} · ${display}${unit}`;
        return `<div class="ab-bar" title="${label}" style="--row:${i}">
          <span class="ab-sr">${labels[i]} </span><i aria-hidden="true" style="--series:${color(i)};--score:${width}%"></i><span>${display}${unit}</span>
        </div>`;
      }).join('');
      charts.push(`<figure><figcaption>${title}</figcaption>${bars}</figure>`);
    }
    scores[study].forEach((rows, b) => {
      const cells = rows.map(row => row.split(' '));
      if (benchmark < 0) {
        addChart(benchmarks[b], cells.map(row => row.at(-1)), false, b === 0);
      } else if (b === benchmark) {
        const hasParams = study === 2 && b === 0;
        metrics[b].forEach((name, j) => addChart(name, cells.map(row => row[j + Number(hasParams)]), false, b === 0 && name === 'Average'));
        if (hasParams) addChart('Parameters', cells.map(row => row[0]), true);
      }
    });
    const heading = study === 3 ? 'SLG depth' : 'Execution horizon';
    return `${study >= 3 ? `<h3>${heading}</h3>` : ''}<div class="ab-key">${key}</div><div class="ab-plots">${charts.join('')}</div>`;
  }

  function render() {
    const benchmark = view.selectedIndex - 1;
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === selected)));
    let content = plot(selected, benchmark);
    if (selected === 3 && benchmark <= 0) content += plot(4, benchmark);
    figures.innerHTML = content;
    replayBars(figures);
  }

  buttons.forEach((button, i) => button.addEventListener('click', () => {
    selected = i;
    render();
  }));
  view.addEventListener('change', render);
  render();
})();

(() => {
  const showcase = document.querySelector('#demo .video-showcase');
  const demoVideo = showcase?.querySelector('#showcase-demo-video');
  if (!showcase || !demoVideo) return;
  let inView = false;
  function syncDemoPlayback() {
    const modalOpen = document.querySelector('#video-viewer')?.open;
    if (inView && !document.hidden && !modalOpen) demoVideo.play().catch(() => {});
    else demoVideo.pause();
  }
  const obs = new IntersectionObserver(entries => {
    inView = entries.some(e => e.isIntersecting);
    syncDemoPlayback();
  }, { threshold: 0.15 });
  obs.observe(showcase);
  document.addEventListener('visibilitychange', syncDemoPlayback);
})();

(() => {
  const simCards = [...document.querySelectorAll('.video-card')];
  const realCards = [...document.querySelectorAll('.rw-video-card')];
  const allCards = [...simCards, ...realCards];
  const visible = new Set();
  const viewer = document.querySelector('#video-viewer');
  const player = viewer.querySelector('video');
  const speed = viewer.querySelector('select');
  let activeCard;
  function playCard(card) {
    const clip = card.querySelector('video');
    if (viewer.open || document.hidden || card.hidden || !visible.has(card)) {
      clip.pause();
      return;
    }
    if (!clip.hasAttribute('src')) clip.src = card.dataset.file;
    clip.play().catch(() => {});
  }
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting) visible.add(entry.target);
      else visible.delete(entry.target);
      playCard(entry.target);
    }
  });
  for (const card of allCards) {
    const clip = card.querySelector('video');
    clip.addEventListener('playing', () => {
      const reveal = () => { if (!clip.paused) clip.classList.add('playing'); };
      if (clip.requestVideoFrameCallback) clip.requestVideoFrameCallback(reveal);
      else reveal();
    });
    clip.addEventListener('pause', () => clip.classList.remove('playing'));
    observer.observe(card);
  }
  document.addEventListener('visibilitychange', () => {
    visible.forEach(playCard);
    if (document.hidden) player.pause();
  });
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const cancelEntrance = card => card.getAnimations().find(animation => animation.id === 'rollout-enter')?.cancel();
  reducedMotion.addEventListener('change', () => { if (reducedMotion.matches) simCards.forEach(cancelEntrance); });
  const filters = [...document.querySelectorAll('.clip-filters button')];
  for (const button of filters) {
    button.addEventListener('click', () => {
      filters.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
      let order = 0;
      for (const card of simCards) {
        cancelEntrance(card);
        card.hidden = button.dataset.group !== '-1' && button.dataset.group !== card.dataset.benchmarkGroup;
        if (!card.hidden && !reducedMotion.matches) {
          card.animate([{opacity: 0, translate: '0 7px'}, {opacity: 1, translate: 'none'}],
            {id: 'rollout-enter', duration: 260, delay: order++ * 14, easing: 'ease-out', fill: 'backwards'});
        }
        playCard(card);
      }
    });
  }
  for (const card of allCards) {
    card.addEventListener('click', () => {
      activeCard = card;
      const clip = card.querySelector('video');
      const isReal = card.classList.contains('rw-video-card');
      viewer.classList.toggle('is-wide', isReal);
      viewer.querySelector('#video-group').textContent = isReal
        ? card.dataset.group
        : card.querySelector('.clip-label').textContent;
      viewer.querySelector('#video-title').textContent = isReal
        ? card.querySelector('.rw-card-desc').textContent
        : card.querySelector('.clip-instruction').textContent;
      player.poster = clip.poster;
      player.src = card.dataset.file;
      player.currentTime = clip.currentTime;
      player.playbackRate = Number(speed.value);
      viewer.showModal();
      visible.forEach(playCard);
      viewer.querySelector('#video-close').focus();
      player.play().catch(() => {});
    });
  }
  speed.addEventListener('change', () => { player.playbackRate = Number(speed.value); });
  viewer.querySelector('#video-close').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => { if (event.target === viewer) viewer.close(); });
  viewer.addEventListener('close', () => {
    player.pause();
    player.removeAttribute('src');
    player.load();
    viewer.classList.remove('is-wide');
    activeCard?.focus({preventScroll:true});
    visible.forEach(playCard);
  });
})();

(() => {
  const header = document.querySelector('.site-header');
  const links = [...header.querySelectorAll('nav a')];
  const sections = links.map(link => document.querySelector(link.hash));
  let queued = false;
  function updateHeader() {
    queued = false;
    const end = document.documentElement.scrollHeight - innerHeight;
    const progress = Math.max(0, Math.min(1, scrollY / (end || 1)));
    header.style.setProperty('--scroll', progress);
    header.classList.toggle('is-scrolled', scrollY > 20);
    const line = Math.max(header.offsetHeight + 1, 90, innerHeight * .18);
    const current = progress >= .9999 ? sections.at(-1)
      : sections.findLast(section => section.getBoundingClientRect().top <= line);
    for (const [i, link] of links.entries()) {
      if (sections[i] === current) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
  }
  function scheduleHeader() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(updateHeader);
  }
  addEventListener('scroll', scheduleHeader, {passive: true});
  addEventListener('resize', scheduleHeader);
  new ResizeObserver(scheduleHeader).observe(document.body);
  updateHeader();

  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const panels = document.querySelectorAll('#overview .abstract-card, #overview .paper-figure, #demo .video-showcase, #method .paper-figure, .score-comparison, #efficiency, .ab-panel, #real-world .rw-platform-figure, #real-world .rw-setup-card, #real-world .rw-video-grid, #real-world .rw-results-card, #rollouts .video-grid, #citation pre');
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.intersectionRatio >= .12) reveal(entry.target);
    }
  }, {threshold: .12});
  function reveal(panel) {
    panel.classList.add('is-revealed');
    observer.unobserve(panel);
  }
  for (const panel of panels) {
    panel.classList.add('reveal');
    if (reduced.matches) reveal(panel);
    else observer.observe(panel);
  }
  document.addEventListener('focusin', event => {
    const panel = event.target.closest('.reveal:not(.is-revealed)');
    if (panel) reveal(panel);
  });
  reduced.addEventListener('change', () => { if (reduced.matches) panels.forEach(reveal); });

  if (reduced.matches) return;
  const counters = [];
  for (const metric of document.querySelectorAll('.stats dd')) {
    const label = metric.textContent;
    metric.setAttribute('aria-label', label);
    const digits = document.createElement('span');
    digits.setAttribute('aria-hidden', 'true');
    for (const token of label.split(/(\d+(?:\.\d+)?)/)) {
      if (!/^\d/.test(token)) { digits.append(token); continue; }
      const slot = document.createElement('span');
      const number = document.createElement('span');
      slot.className = 'count-slot';
      slot.dataset.end = token;
      slot.append(number);
      digits.append(slot);
      counters.push({number, target: Number(token), decimals: (token.split('.')[1] || '').length});
    }
    metric.replaceChildren(digits);
  }
  const start = performance.now();
  function count(now) {
    const t = reduced.matches ? 1 : Math.min(1, Math.max(0, (now - start) / 750));
    const eased = 1 - (1 - t) ** 3;
    for (const {number, target, decimals} of counters) number.textContent = (target * eased).toFixed(decimals);
    if (t < 1) requestAnimationFrame(count);
  }
  count(start);
})();
