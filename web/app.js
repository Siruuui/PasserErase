(() => {
  'use strict';

  const JOB_POLL_INTERVAL_MS = 500;
  const $ = (selector) => document.querySelector(selector);
  const els = {
    file: $('#file-input'), upload: $('#upload-card'), browse: $('#browse-button'),
    examples: $('#examples-grid'), service: $('#service-label'),
    name: $('#preview-name'), state: $('#preview-state'), original: $('#original-image'),
    result: $('#result-image'), resultClip: $('#result-clip'), stage: $('#compare-stage'),
    divider: $('#compare-divider'), range: $('#compare-range'), empty: $('#empty-state'),
    process: $('#process-button'), computeNote: $('#compute-note'), overlay: $('#processing-overlay'),
    processingTitle: $('#processing-title'), processingDetail: $('#processing-detail'),
    metricTime: $('#metric-time'), metricPeople: $('#metric-people'), metricRoles: $('#metric-roles'),
    download: $('#download-button'), quality: $('#quality-value'), caption: $('#preview-caption'), processLabel: $('#process-label'),
    stageCurrent: $('#stage-current'), stageProgressLabel: $('#stage-progress-label'), stageProgressPercent: $('#stage-progress-percent'),
    stageProgressBar: $('#stage-progress-bar'), stageProgressTrack: $('.stage-progress-track'), stageError: $('#stage-error'), stageSkipped: $('#stage-skipped')
  };
  let info = {inference_enabled: false, examples: [], modes: {}};
  let current = null;
  let mode = 'quality';
  let jobVersion = 0;
  let pollTimer = null;
  let localUrl = null;
  let activeExampleCard = null;

  const safeUrl = (value) => typeof value === 'string' && value.trim() ? value : '';
  const resetMetrics = () => {
    els.metricTime.textContent = '—'; els.metricPeople.textContent = '—'; els.metricRoles.textContent = '—';
    els.quality.textContent = '等待结果';
  };
  const setModeButtons = () => document.querySelectorAll('.mode-option').forEach((button) => {
    const selected = button.dataset.mode === mode;
    button.classList.toggle('selected', selected);
    button.setAttribute('aria-pressed', String(selected));
    button.disabled = Boolean(current?.processing);
    const label = button.querySelector('[data-role-model]');
    const model = info.modes[button.dataset.mode]?.role_model;
    label.textContent = typeof model === 'string' ? model.replace(/^qwen/i, 'Qwen').replace(/(\d)b\b/i, '$1B') : '';
    label.hidden = !label.textContent;
  });
  const modeAvailable = (selectedMode = mode) => {
    const route = info.modes[selectedMode];
    return info.inference_enabled && Boolean(route) && route.available === true;
  };
  const modeUnavailableReason = (selectedMode = mode) => {
    const route = info.modes[selectedMode];
    if (route && route.available === false && typeof route.reason === 'string' && route.reason.trim()) return route.reason;
    if (!info.inference_enabled) return '推理服务未启用；可继续浏览历史案例。';
    return '当前处理模式不可用。';
  };
  const updateServiceLabel = () => {
    els.service.textContent = info.inference_enabled ? '服务已连接' : '预览模式';
    els.service.previousElementSibling?.classList.toggle('offline', !info.inference_enabled);
  };
  const clearJob = () => {
    jobVersion += 1;
    if (pollTimer) window.clearTimeout(pollTimer);
    pollTimer = null;
    els.overlay.hidden = true;
  };
  const currentArtifacts = () => current?.artifacts;
  const stageDefinitions = [
    {key: 'input', label: '原图', artifact: null, missing: '选择照片后显示原图'},
    {key: 'segmentation', label: '人物分割', artifact: 'segmentation', missing: '等待人物分割', historicalMissing: '该历史案例未保存人物分割图'},
    {key: 'roles', label: '主体与路人区分', artifact: 'roles', missing: '等待主体与路人区分', historicalMissing: '该历史案例未保存角色区分图'},
    {key: 'alpha', label: '抠图蒙版', artifact: 'alpha', skippedKey: 'alpha', missing: '等待抠图蒙版', historicalMissing: '该历史案例未保存抠图蒙版'},
    {key: 'foreground', label: '透明前景', artifact: 'foreground', skippedKey: 'foreground', missing: '等待透明前景', historicalMissing: '该历史案例未保存透明前景'},
    {key: 'background', label: '背景修复', artifact: 'background', skippedKey: 'background', missing: '等待背景修复', historicalMissing: '该历史案例未保存修复背景'},
    {key: 'result', label: '处理结果', artifact: 'result', missing: '等待结果合成', historicalMissing: '该历史案例未保存处理结果'}
  ];
  const refreshStages = () => {
    const artifacts = currentArtifacts() || {};
    const skipped = Array.isArray(current?.progress?.skipped) ? current.progress.skipped : [];
    let available = 0;
    for (const definition of stageDefinitions) {
      const card = document.querySelector(`[data-stage-card="${definition.key}"]`);
      const image = card.querySelector('[data-stage-image]');
      const placeholder = card.querySelector('[data-stage-placeholder]');
      const badge = card.querySelector('[data-stage-badge]');
      const openButton = card.querySelector('[data-stage-open]');
      const skippedHere = definition.skippedKey && skipped.includes(definition.skippedKey);
      const source = definition.artifact ? safeUrl(artifacts[definition.artifact]) : safeUrl(current?.sourceUrl);
      const ready = Boolean(source);
      const wrap = card.querySelector('.stage-image-wrap');
      wrap.classList.toggle('checker', definition.key === 'foreground');
      if (ready) {
        available += 1;
        image.src = source;
        image.hidden = false;
        placeholder.hidden = true;
        openButton.hidden = false;
        badge.textContent = '已就绪';
        card.classList.add('ready');
      } else {
        image.removeAttribute('src');
        image.hidden = true;
        openButton.hidden = true;
        placeholder.textContent = skippedHere
          ? '该阶段已跳过，无需生成图像'
          : (current?.kind === 'example' && definition.historicalMissing ? definition.historicalMissing : definition.missing);
        placeholder.hidden = false;
        badge.textContent = skippedHere ? '无需执行' : (current?.kind === 'example' && definition.historicalMissing ? '未保存' : (current?.processing ? '处理中' : '等待'));
        card.classList.remove('ready');
      }
    }
    const progress = current?.progress;
    const hasProgress = progress && typeof progress === 'object';
    const totalValue = Number(progress?.total_steps);
    const total = Number.isFinite(totalValue) && totalValue > 0 ? Math.floor(totalValue) : 7;
    let completed = hasProgress ? Number(progress.completed_steps) : (current?.kind === 'example' ? available : 0);
    if (!Number.isFinite(completed)) completed = 0;
    completed = Math.max(0, Math.min(total, Math.floor(completed)));
    const percent = Math.round(completed / total * 100);
    const stage = hasProgress && typeof progress.stage === 'string' && progress.stage.trim()
      ? progress.stage
      : (current?.kind === 'example' ? '历史案例预览' : (current?.processing ? '正在处理' : (current ? '等待开始' : '选择照片后显示逐阶段结果')));
    els.stageCurrent.textContent = stage;
    els.stageProgressLabel.textContent = `阶段完成数 ${completed}/${total}`;
    els.stageProgressPercent.textContent = `${percent}%`;
    els.stageProgressBar.style.width = `${percent}%`;
    els.stageProgressTrack.setAttribute('aria-valuenow', String(completed));
    els.stageProgressTrack.setAttribute('aria-valuemax', String(total));
    const skippedLabels = skipped.map((key) => stageDefinitions.find((item) => item.key === key)?.label).filter(Boolean);
    els.stageSkipped.hidden = skippedLabels.length === 0;
    els.stageSkipped.textContent = skippedLabels.length ? `无需执行：${skippedLabels.join('、')}` : '';
    els.stageError.hidden = !current?.error;
    els.stageError.textContent = current?.error ? `处理失败：${current.error}` : '';
  };
  const refreshView = () => {
    const artifacts = currentArtifacts() || {};
    const resultUrl = safeUrl(artifacts.result) || (current?.kind === 'upload' && current?.done ? safeUrl(current.artifacts?.result) : '');
    const displayResult = resultUrl || (current?.kind === 'example' ? safeUrl(current.sourceUrl) : '');
    els.result.hidden = !displayResult;
    if (displayResult) els.result.src = displayResult;
    els.download.disabled = !resultUrl;
    if (resultUrl) els.download.dataset.url = resultUrl;
    else delete els.download.dataset.url;
    els.state.textContent = current?.kind === 'example' ? '案例预览' : (current?.done ? '处理完成' : '只读预览');
    els.caption.textContent = resultUrl ? '拖动分隔线查看原图与处理结果' : (current ? '已显示原图' : '选择案例或上传照片开始');
    updateCompare();
    const complete = current?.kind === 'example' ? Boolean(safeUrl(current.artifacts?.result)) : Boolean(current?.done);
    updateMetrics(current?.metrics, complete);
    refreshStages();
  };
  const updateCompare = () => {
    setModeButtons();
    const hasOriginal = Boolean(current?.sourceUrl);
    const artifact = currentArtifacts() || {};
    const hasResult = Boolean(safeUrl(artifact.result)) || Boolean(current?.kind === 'upload' && current?.done && safeUrl(current.artifacts?.result));
    const preview = hasResult ? safeUrl(artifact.result) : (current?.kind === 'example' ? safeUrl(current.sourceUrl) : '');
    els.empty.hidden = Boolean(hasOriginal);
    els.original.hidden = !hasOriginal;
    if (hasOriginal) els.original.src = current.sourceUrl;
    els.resultClip.hidden = !preview || !hasOriginal || !hasResult;
    els.divider.hidden = !hasOriginal || !hasResult;
    els.range.hidden = !hasOriginal || !hasResult;
    $('#label-original').hidden = !hasOriginal || !hasResult;
    $('#label-result').hidden = !hasOriginal || !hasResult;
    if (preview && hasOriginal && hasResult) els.result.src = preview;
    els.result.style.width = `${els.stage.clientWidth}px`;
    els.resultClip.style.width = hasResult ? `${100 - Number(els.range.value)}%` : '0%';
    els.divider.style.left = `${els.range.value}%`;
    if (current?.kind === 'example' && !hasResult) {
      els.resultClip.hidden = true; els.divider.hidden = true; els.range.hidden = true;
      $('#label-original').hidden = true; $('#label-result').hidden = true;
    }
    const usable = current?.kind === 'upload' && Boolean(modeAvailable() && current?.blob && !current?.done);
    els.process.disabled = !usable || Boolean(current?.processing);
    els.processLabel.textContent = current?.kind === 'example' ? '当前为已完成案例' : '处理当前照片';
    let note = modeUnavailableReason();
    if (current?.processing) note = '正在处理当前照片…';
    else if (modeAvailable()) note = current?.kind === 'upload' ? '已准备好处理当前照片' : '上传照片即可使用当前路线';
    els.computeNote.textContent = note;
  };
  const updateMetrics = (metrics, complete = false) => {
    if (!metrics || typeof metrics !== 'object') {
      els.metricTime.textContent = '—'; els.metricPeople.textContent = '—'; els.metricRoles.textContent = '—';
      els.quality.textContent = complete ? '已完成' : '等待结果';
      return;
    }
    const seconds = metrics.end_to_end_s;
    els.metricTime.textContent = Number.isFinite(seconds) ? `${seconds.toFixed(seconds < 10 ? 2 : 1)} 秒` : '—';
    const people = metrics.detected_people;
    els.metricPeople.textContent = Number.isFinite(people) ? `${people} 人` : '—';
    const decision = metrics.decision && typeof metrics.decision === 'object' ? metrics.decision : {};
    const subjectCount = Array.isArray(decision.subjects) ? decision.subjects.length : null;
    const bystanderCount = Array.isArray(decision.bystanders) ? decision.bystanders.length : null;
    const uncertainCount = Array.isArray(decision.uncertain) ? decision.uncertain.length : null;
    els.metricRoles.textContent = subjectCount === null && bystanderCount === null && uncertainCount === null ? '—' : `${subjectCount ?? 0} 主体 · ${bystanderCount ?? 0} 路人${uncertainCount ? ` · ${uncertainCount} 待确认` : ''}`;
    els.quality.textContent = complete ? '已完成' : '等待结果';
  };
  const selectExample = (example, card) => {
    clearJob();
    if (localUrl) { URL.revokeObjectURL(localUrl); localUrl = null; }
    current = {kind: 'example', example, sourceUrl: safeUrl(example.input), artifacts: example.artifacts,
      metrics: example.metrics, progress: example.progress || null, error: ''};
    if (activeExampleCard) activeExampleCard.classList.remove('active');
    activeExampleCard = card || null;
    if (activeExampleCard) activeExampleCard.classList.add('active');
    els.name.textContent = example.name || '案例预览';
    els.state.textContent = '案例预览';
    els.overlay.hidden = true;
    resetMetrics();
    refreshView();
  };
  const selectUpload = (file) => {
    if (!file || !/^image\/(jpeg|png|webp)$/i.test(file.type)) {
      els.computeNote.textContent = '请选择 JPG、PNG 或 WebP 图片';
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      els.computeNote.textContent = '图片超过 20 MiB，请选择更小的文件';
      return;
    }
    clearJob();
    if (localUrl) URL.revokeObjectURL(localUrl);
    localUrl = URL.createObjectURL(file);
    current = {kind: 'upload', blob: file, sourceUrl: localUrl, processing: false, done: false, artifacts: {}, progress: null, error: ''};
    if (activeExampleCard) activeExampleCard.classList.remove('active');
    activeExampleCard = null;
    els.name.textContent = file.name;
    els.state.textContent = info.inference_enabled ? '本地预览' : '只读预览';
    resetMetrics(); refreshView();
  };
  const createExampleCard = (example) => {
    const card = document.createElement('button');
    card.type = 'button'; card.className = 'example-card';
    const thumb = document.createElement('span'); thumb.className = 'example-thumb';
    const imageUrl = safeUrl(example.input);
    if (imageUrl) {
      const image = document.createElement('img'); image.src = imageUrl; image.alt = example.name || '案例照片'; image.loading = 'lazy';
      thumb.append(image);
    }
    const meta = document.createElement('span'); meta.className = 'example-meta';
    const title = document.createElement('strong'); title.textContent = example.name || '案例';
    meta.append(title); card.append(thumb, meta);
    card.addEventListener('click', () => selectExample(example, card));
    return card;
  };
  const loadInfo = async () => {
    try {
      const response = await fetch('/api/info', {headers: {Accept: 'application/json'}});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (!payload || typeof payload !== 'object') throw new Error('无效的服务信息');
      info = {
        inference_enabled: payload.inference_enabled === true,
        examples: Array.isArray(payload.examples) ? payload.examples : [],
        modes: payload.modes && typeof payload.modes === 'object' ? payload.modes : {}
      };
      setModeButtons();
      updateServiceLabel();
      els.examples.replaceChildren();
      const examples = info.examples.filter((example) => example && typeof example === 'object' && safeUrl(example.input));
      if (!examples.length) {
        const empty = document.createElement('div'); empty.className = 'examples-loading'; empty.textContent = '暂无可用案例'; els.examples.append(empty);
      } else examples.forEach((example) => els.examples.append(createExampleCard(example)));
      if (!current && examples.length) selectExample(examples[0], els.examples.querySelector('.example-card'));
      else updateCompare();
    } catch (error) {
      els.service.textContent = '服务暂不可用';
      els.examples.replaceChildren();
      const message = document.createElement('div'); message.className = 'examples-loading'; message.textContent = '案例加载失败，请确认工作台服务已启动'; els.examples.append(message);
      els.computeNote.textContent = '无法连接服务，请刷新页面重试';
    }
  };
  const pollJob = async (id, version) => {
    if (version !== jobVersion || !current) return;
    try {
      const response = await fetch(`/api/jobs/${encodeURIComponent(id)}`, {headers: {Accept: 'application/json'}});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const job = await response.json();
      if (version !== jobVersion || !current || current.jobId !== id) return;
      if (job.status === 'done') {
        current.processing = false; current.done = true;
        current.artifacts = {...(current.artifacts || {}), ...(job.artifacts && typeof job.artifacts === 'object' ? job.artifacts : {})};
        current.metrics = job.metrics || null;
        current.progress = {stage: '处理完成', completed_steps: 7, total_steps: 7, skipped: Array.isArray(job.progress?.skipped) ? job.progress.skipped : (current.progress?.skipped || [])};
        current.error = '';
        current.sourceUrl = safeUrl(job.input) || current.sourceUrl;
        els.overlay.hidden = true;
        refreshView(); return;
      }
      current.artifacts = {...(current.artifacts || {}), ...(job.artifacts && typeof job.artifacts === 'object' ? job.artifacts : {})};
      if (job.progress && typeof job.progress === 'object') current.progress = job.progress;
      if (job.status === 'failed') throw new Error(typeof job.error === 'string' ? job.error : '处理失败');
      els.processingDetail.textContent = job.status === 'queued' ? '任务排队中，请稍候' : '正在识别并处理画面中的人物';
      refreshView();
      pollTimer = window.setTimeout(() => pollJob(id, version), JOB_POLL_INTERVAL_MS);
    } catch (error) {
      if (version !== jobVersion || !current) return;
      current.processing = false; updateCompare();
      els.processingTitle.textContent = '处理未完成';
      current.error = error instanceof Error ? error.message : '服务请求失败';
      els.processingDetail.textContent = current.error;
      els.overlay.classList.add('error');
      $('.spinner').hidden = true;
      els.overlay.hidden = false;
      refreshView();
    }
  };
  const startProcessing = async () => {
    if (!current || current.processing || !modeAvailable()) return;
    if (!(current.blob instanceof Blob)) return;
    current.processing = true; current.done = false; current.error = '';
    current.artifacts = {}; current.metrics = null; current.jobId = null;
    current.progress = {stage: '正在提交任务', completed_steps: 0, total_steps: 7, skipped: []};
    const version = ++jobVersion;
    els.processingTitle.textContent = '正在处理照片'; els.processingDetail.textContent = '正在提交任务…';
    els.overlay.classList.remove('error'); $('.spinner').hidden = false;
    els.overlay.hidden = false; refreshView();
    try {
      const response = await fetch(`/api/jobs?mode=${encodeURIComponent(mode)}`, {
        method: 'POST', headers: {'Content-Type': current.blob.type || 'application/octet-stream', Accept: 'application/json'}, body: current.blob
      });
      if (version !== jobVersion || !current) return;
      if (!response.ok) {
        const problem = await response.json().catch(() => null);
        const message = problem && typeof problem.error === 'string' ? problem.error : (problem && typeof problem.detail === 'string' ? problem.detail : `提交失败（HTTP ${response.status}）`);
        throw new Error(message);
      }
      const job = await response.json();
      if (!job || typeof job.id !== 'string' || !job.id) throw new Error('服务返回了无效任务编号');
      current.jobId = job.id;
      if (job.progress && typeof job.progress === 'object') current.progress = job.progress;
      else current.progress = {stage: job.status === 'queued' ? '任务排队中' : '任务已提交', completed_steps: 0, total_steps: 7, skipped: []};
      els.processingDetail.textContent = job.status === 'queued' ? '任务排队中，请稍候' : '正在识别并处理画面中的人物';
      refreshView();
      pollTimer = window.setTimeout(() => pollJob(job.id, version), JOB_POLL_INTERVAL_MS);
    } catch (error) {
      if (version !== jobVersion || !current) return;
      current.processing = false; updateCompare();
      els.processingTitle.textContent = '提交失败';
      current.error = error instanceof Error ? error.message : '提交任务失败';
      els.processingDetail.textContent = current.error;
      els.overlay.classList.add('error'); $('.spinner').hidden = true; els.overlay.hidden = false;
      refreshView();
    }
  };

  els.browse.addEventListener('click', (event) => { event.stopPropagation(); els.file.click(); });
  els.upload.addEventListener('click', (event) => { if (event.target === els.upload || event.target.closest('.upload-icon,.upload-copy,.upload-hint')) els.file.click(); });
  els.file.addEventListener('change', () => { const file = els.file.files?.[0]; selectUpload(file); els.file.value = ''; });
  els.upload.addEventListener('dragover', (event) => { event.preventDefault(); els.upload.classList.add('drag-over'); });
  els.upload.addEventListener('dragleave', (event) => { if (!els.upload.contains(event.relatedTarget)) els.upload.classList.remove('drag-over'); });
  els.upload.addEventListener('drop', (event) => { event.preventDefault(); els.upload.classList.remove('drag-over'); selectUpload(event.dataTransfer?.files?.[0]); });
  window.addEventListener('paste', (event) => {
    const item = Array.from(event.clipboardData?.items || []).find((entry) => entry.type && /^image\/(jpeg|png|webp)$/i.test(entry.type));
    const file = item?.getAsFile(); if (file) selectUpload(file);
  });
  window.addEventListener('resize', () => { els.result.style.width = `${els.stage.clientWidth}px`; });
  document.querySelectorAll('.mode-option').forEach((button) => button.addEventListener('click', () => {
    if (current?.processing) return;
    const nextMode = button.dataset.mode;
    if (nextMode === mode) return;
    mode = nextMode;
    els.overlay.hidden = true;
    setModeButtons();
    updateServiceLabel();
    resetMetrics();
    if (current?.kind === 'example') {
      current.progress = current.example.progress || null;
      refreshView();
      return;
    }
    if (current?.kind === 'upload') {
      current.done = false; current.artifacts = {}; current.metrics = null; current.jobId = null;
      current.progress = null; current.error = ''; current.mode = mode;
      els.state.textContent = info.inference_enabled ? '本地预览' : '只读预览';
      refreshView();
      return;
    }
    updateCompare();
    refreshStages();
  }));
  els.process.addEventListener('click', startProcessing);
  els.range.addEventListener('input', () => {
    const value = Number(els.range.value); els.resultClip.style.width = `${100 - value}%`; els.divider.style.left = `${value}%`;
  });
  const stagePreview = $('#stage-preview-dialog');
  const stagePreviewImage = $('#stage-preview-image');
  const openStageImage = (target) => {
    const card = target.closest('[data-stage-card]');
    const image = card?.querySelector('[data-stage-image]');
    if (!image || image.hidden || !image.hasAttribute('src')) return;
    stagePreviewImage.src = image.src;
    stagePreviewImage.alt = image.alt;
    stagePreviewImage.classList.toggle('checker', card.dataset.stageCard === 'foreground');
    stagePreview.showModal();
  };
  document.querySelectorAll('[data-stage-image]').forEach((image) => image.addEventListener('click', () => openStageImage(image)));
  document.querySelectorAll('[data-stage-open]').forEach((button) => button.addEventListener('click', () => openStageImage(button)));
  stagePreview.addEventListener('click', (event) => {
    if (event.target === stagePreview) stagePreview.close();
  });
  stagePreview.addEventListener('close', () => {
    if (!stagePreview.open) stagePreviewImage.removeAttribute('src');
  });
  els.download.addEventListener('click', async () => {
    const url = safeUrl(els.download.dataset.url); if (!url) return;
    try {
      const response = await fetch(url); if (!response.ok) throw new Error('下载失败');
      const blob = await response.blob(); const temporary = URL.createObjectURL(blob);
      const ext = {'image/webp':'webp', 'image/jpeg':'jpg', 'image/png':'png'}[blob.type] || 'png';
      const link = document.createElement('a'); link.href = temporary; link.download = 'PasserErase-result.' + ext;
      document.body.append(link); link.click(); link.remove(); URL.revokeObjectURL(temporary);
    } catch {
      const link = document.createElement('a'); link.href = url; link.download = ''; link.target = '_blank'; link.rel = 'noopener'; link.click();
    }
  });
  $('#reset-button').addEventListener('click', () => {
    clearJob(); current = null;
    if (localUrl) { URL.revokeObjectURL(localUrl); localUrl = null; }
    if (activeExampleCard) activeExampleCard.classList.remove('active'); activeExampleCard = null;
    els.name.textContent = '选择案例或上传照片开始'; els.state.textContent = '只读预览';
    resetMetrics(); refreshView();
  });
  resetMetrics(); setModeButtons(); void loadInfo();
})();
