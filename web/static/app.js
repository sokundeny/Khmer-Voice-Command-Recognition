// Khmer Voice Commands — client.
// Every clip (microphone, upload or sample) is decoded in the browser, mixed to
// mono and resampled to 16 kHz WAV, so the server always gets the format the
// models were trained on.

(() => {
  const $ = (sel) => document.querySelector(sel);
  const NS = "http://www.w3.org/2000/svg";
  const SR = 16000;
  const MAX_RECORD_S = 2.5;

  const pct = (v, d = 0) => `${(v * 100).toFixed(d)}%`;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const svgEl = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };

  const state = {
    info: null,
    source: "record",   // record | upload | sample
    clip: null,         // { wav, envelope, duration, url, label }
    sample: null,       // { filename, label } when source === "sample"
    busy: false,
  };

  // ================= views =================

  const TITLES = {
    try: ["Say a Khmer command", () => "A classical model and a quantum model both listen to your clip and guess which word you said."],
    compare: ["Classical vs quantum", () => state.info
      ? `Both models were tested on ${state.info.dataset.test_recordings} clips from ${state.info.dataset.test_speaker}, a speaker neither model heard during training.`
      : "How well each model recognises a voice it never heard in training."],
  };

  function showView() {
    const view = location.hash === "#compare" ? "compare" : "try";
    $("#page-title").textContent = TITLES[view][0];
    $("#page-sub").textContent = TITLES[view][1]();
    $("#view-try").hidden = view !== "try";
    $("#view-compare").hidden = view !== "compare";
    document.querySelectorAll(".nav__item").forEach((a) => {
      if (a.dataset.view === view) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    document.title = view === "compare"
      ? "Compare models · Khmer Voice Commands"
      : "Try it · Khmer Voice Commands";
    if (view === "compare" && state.info) drawChart();
  }
  window.addEventListener("hashchange", () => { showView(); window.scrollTo(0, 0); });

  // ================= audio helpers =================

  let audioCtx;
  const ctx = () => (audioCtx ||= new (window.AudioContext || window.webkitAudioContext)());

  async function toMono16k(arrayBuffer) {
    const decoded = await ctx().decodeAudioData(arrayBuffer.slice(0));
    const length = Math.max(1, Math.ceil(decoded.duration * SR));
    const offline = new OfflineAudioContext(1, length, SR);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start();
    return (await offline.startRendering()).getChannelData(0);
  }

  function encodeWav(samples) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const str = (o, s) => [...s].forEach((c, i) => view.setUint8(o + i, c.charCodeAt(0)));
    str(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
    str(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, SR, true); view.setUint32(28, SR * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    str(36, "data"); view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function envelopeOf(samples, points = 120) {
    const out = [];
    const size = Math.max(1, Math.floor(samples.length / points));
    let peak = 1e-9;
    for (let p = 0; p < points; p++) {
      let m = 0;
      for (let i = p * size; i < Math.min(samples.length, (p + 1) * size); i++) m = Math.max(m, Math.abs(samples[i]));
      out.push(m);
      peak = Math.max(peak, m);
    }
    return out.map((v) => v / peak);
  }

  async function setClip(arrayBuffer, label) {
    const samples = await toMono16k(arrayBuffer);
    const duration = samples.length / SR;
    if (duration < 0.3) throw new Error(`That clip is only ${duration.toFixed(1)} s long. Say the word a little slower.`);
    stopPlayback();
    if (state.clip?.url) URL.revokeObjectURL(state.clip.url);
    const wav = encodeWav(samples);
    state.clip = { wav, envelope: envelopeOf(samples), duration, url: URL.createObjectURL(wav), label };
    drawWave(state.clip.envelope);
    setMeta(`${label} · ${duration.toFixed(2)} s`);
    $("#clip").hidden = false;
    updatePredict();
  }

  function clearClip() {
    stopPlayback();
    if (state.clip?.url) URL.revokeObjectURL(state.clip.url);
    state.clip = null;
    $("#clip").hidden = true;
    updatePredict();
  }

  function drawWave(envelope, speech, duration) {
    const svg = $("#wave-svg");
    svg.replaceChildren();
    const w = 300, h = 40, n = envelope.length, step = w / n, bw = Math.max(1, step * 0.55);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    envelope.forEach((v, i) => {
      const bh = Math.max(1.5, v * (h - 2));
      const t = duration ? ((i + 0.5) / n) * duration : 0;
      const fill = speech ? (t >= speech.start_s && t <= speech.end_s ? "#ffffff" : "#4a4a4a") : "#b4b4b4";
      svgEl("rect", { x: (i * step + (step - bw) / 2).toFixed(2), y: ((h - bh) / 2).toFixed(2), width: bw.toFixed(2), height: bh.toFixed(2), rx: 0.8, fill, "data-base": fill }, svg);
    });
    // Redrawn mid-playback (a prediction arrived): repaint, keeping one timer loop.
    if (!player.paused || player.currentTime > 0) { cancelAnimationFrame(frame); tick(); }
  }

  // ================= playback (like a voice message) =================
  // One player for the current clip. While it plays, the bars it has passed
  // turn white and the time counts up; clicking the wave jumps there.

  const player = new Audio();
  const PLAY_ICON = "M8 5.5v13l10.5-6.5z";
  const PAUSE_ICON = "M7 5h3.5v14H7zM13.5 5H17v14h-3.5z";
  let idleMeta = "";
  let frame = 0;

  function setMeta(text) {
    idleMeta = text;
    if (player.paused && !(player.currentTime > 0)) $("#clip-meta").textContent = text;
  }

  function paintProgress(p) {
    const bars = $("#wave-svg").querySelectorAll("rect");
    bars.forEach((bar, i) => {
      const played = (i + 0.5) / bars.length <= p;
      bar.setAttribute("fill", p <= 0 ? bar.dataset.base : played ? "#ffffff" : "#4a4a4a");
    });
  }

  function showPlaying(on) {
    const btn = $("#play-btn");
    btn.classList.toggle("is-playing", on);
    btn.setAttribute("aria-label", on ? "Pause the clip" : "Play the clip");
    btn.querySelector("path").setAttribute("d", on ? PAUSE_ICON : PLAY_ICON);
  }

  function tick() {
    const total = Number.isFinite(player.duration) ? player.duration : state.clip?.duration || 0;
    const now = Math.min(player.currentTime, total);
    paintProgress(total ? now / total : 0);
    $("#clip-meta").textContent = `${now.toFixed(1)} / ${total.toFixed(1)} s`;
    if (!player.paused) frame = requestAnimationFrame(tick);
  }

  function loadPlayer() {
    if (player.dataset.url !== state.clip.url) {
      player.src = state.clip.url;
      player.dataset.url = state.clip.url;
    }
  }

  function stopPlayback() {
    cancelAnimationFrame(frame);
    player.pause();
    player.removeAttribute("src");
    delete player.dataset.url;
    player.load();
    showPlaying(false);
    paintProgress(0);
    $("#clip-meta").textContent = idleMeta;
  }

  player.addEventListener("play", () => { showPlaying(true); cancelAnimationFrame(frame); frame = requestAnimationFrame(tick); });
  player.addEventListener("pause", () => {
    showPlaying(false);
    cancelAnimationFrame(frame);
    if (!player.ended && player.currentTime > 0) tick();   // paused midway: keep the position
  });
  player.addEventListener("ended", () => {
    player.currentTime = 0;
    paintProgress(0);
    $("#clip-meta").textContent = idleMeta;
  });

  $("#play-btn").addEventListener("click", () => {
    if (!state.clip) return;
    if (!player.paused) { player.pause(); return; }
    loadPlayer();
    player.play().catch(() => {});
  });

  $("#wave-svg").addEventListener("click", (event) => {
    if (!state.clip) return;
    const box = event.currentTarget.getBoundingClientRect();
    const p = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
    loadPlayer();
    const seek = () => {
      player.currentTime = p * (Number.isFinite(player.duration) ? player.duration : state.clip.duration);
      player.play().catch(() => {});
    };
    if (player.readyState >= 1) seek();
    else player.addEventListener("loadedmetadata", seek, { once: true });
  });

  // ================= source switch =================

  const sources = ["record", "upload", "sample"];
  function selectSource(source, focus = false) {
    stopRecording();
    state.source = source;
    sources.forEach((s) => {
      const tab = $(`#tab-${s}`), on = s === source;
      tab.setAttribute("aria-selected", on);
      tab.tabIndex = on ? 0 : -1;
      $(`#pane-${s}`).hidden = !on;
      if (on && focus) tab.focus();
    });
    clearClip();
    resetMicText();
    document.querySelectorAll(".sample").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }
  sources.forEach((s, i) => {
    const tab = $(`#tab-${s}`);
    tab.addEventListener("click", () => state.source !== s && selectSource(s));
    tab.addEventListener("keydown", (e) => {
      const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (d) { e.preventDefault(); selectSource(sources[(i + d + sources.length) % sources.length], true); }
    });
  });

  // ================= microphone =================

  let recorder = null, timer = null, started = 0;
  let starting = false, cancelStart = false;   // mic permission / startup in flight

  function stopTimer() { clearInterval(timer); timer = null; }
  const recBtn = $("#rec-btn"), recStatus = $("#rec-status"), recHint = $("#rec-hint");

  function resetMicText() {
    recStatus.textContent = "Tap to record";
    recHint.textContent = "Say one word. Recording stops after 2.5 seconds.";
    recHint.classList.remove("is-error");
  }
  function micError(message) {
    recStatus.textContent = "Microphone unavailable";
    recHint.textContent = message;
    recHint.classList.add("is-error");
  }

  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      micError("This browser can't record here. Open the page at http://localhost:8000, or use Upload.");
      return;
    }
    let stream;
    starting = true;
    cancelStart = false;
    recBtn.setAttribute("aria-pressed", "true");
    $("#rec-name").textContent = "Stop recording";
    recStatus.textContent = "Starting microphone…";
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false } });
    } catch {
      starting = false;
      recBtn.setAttribute("aria-pressed", "false");
      $("#rec-name").textContent = "Record again";
      micError("Microphone access was blocked. Allow it in the browser's address bar, or use Upload.");
      return;
    }
    starting = false;
    if (cancelStart || state.source !== "record") {   // tapped stop (or switched source) before the mic was ready
      stream.getTracks().forEach((t) => t.stop());
      recBtn.setAttribute("aria-pressed", "false");
      $("#rec-name").textContent = "Record again";
      resetMicText();
      return;
    }
    ctx().resume();
    clearClip();
    stopTimer();
    const chunks = [];
    const rec = (recorder = new MediaRecorder(stream));
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      stopTimer();
      recBtn.setAttribute("aria-pressed", "false");
      $("#rec-name").textContent = "Record again";
      if (state.source !== "record") { resetMicText(); return; }   // stopped by switching to Upload or Sample
      if (!chunks.length) {
        micError("The recording was too short. Tap the microphone and say your word.");
        return;
      }
      try {
        await setClip(await new Blob(chunks, { type: rec.mimeType }).arrayBuffer(), "Your recording");
        recStatus.textContent = "Got it";
        recHint.textContent = "Tap the microphone to record again.";
      } catch (err) {
        micError(err.message?.startsWith("That clip") ? err.message : "Couldn't read the recording. Please try again.");
        return;
      }
      // Recording stopped (tapped or hit the time limit): predict right away.
      predict();
    };
    rec.start();
    started = performance.now();
    recHint.classList.remove("is-error");
    recHint.textContent = "Say your word now. Tap again to stop.";
    const tick = () => {
      const s = Math.min((performance.now() - started) / 1000, MAX_RECORD_S);
      recStatus.textContent = `Recording… ${s.toFixed(1)} s`;
      if (s >= MAX_RECORD_S) stopRecording();
    };
    tick();
    timer = setInterval(tick, 100);
  }
  function stopRecording() {
    if (starting) { cancelStart = true; return; }
    if (recorder?.state !== "recording") return;
    stopTimer();   // freeze the counter now; onstop fires asynchronously
    recStatus.textContent = "Processing…";
    recorder.stop();
  }
  recBtn.addEventListener("click", () => {
    if (starting || recorder?.state === "recording") stopRecording();
    else startRecording();
  });

  // ================= upload =================

  const fileInput = $("#file-input"), drop = $("#drop"), dropMain = $("#drop-main");
  async function handleFile(file) {
    if (!file) return;
    dropMain.classList.remove("is-error");
    if (file.size > 5 * 1024 * 1024) {
      dropMain.textContent = "That file is larger than 5 MB. Choose a shorter clip.";
      dropMain.classList.add("is-error");
      return;
    }
    dropMain.textContent = file.name;
    try {
      await setClip(await file.arrayBuffer(), file.name);
    } catch (err) {
      clearClip();
      dropMain.textContent = err.message?.startsWith("That clip") ? err.message : "Couldn't read this file. Try a WAV file.";
      dropMain.classList.add("is-error");
    }
  }
  fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, () => drop.classList.remove("is-over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); handleFile(e.dataTransfer.files[0]); });

  // ================= samples =================

  function buildSampleButtons() {
    const { labels, khmer } = state.info;
    $("#sample-buttons").replaceChildren(...labels.map((label) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "sample";
      b.dataset.label = label;
      b.setAttribute("aria-pressed", "false");
      b.innerHTML = `<span lang="km">${esc(khmer[label])}</span><small>${esc(label)}</small>`;
      b.addEventListener("click", () => pickSample(label));
      return b;
    }));
  }

  async function loadSample(sample) {
    state.sample = sample;
    document.querySelectorAll(".sample").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.label === sample.label)));
    try {
      const res = await fetch(`/api/sample-audio/${encodeURIComponent(sample.filename)}`);
      if (!res.ok) throw new Error();
      const buf = await res.arrayBuffer();
      if (state.sample !== sample || state.source !== "sample") return;
      const n = sample.filename.match(/_(\d+)\.wav$/)?.[1];
      await setClip(buf, `Sample “${sample.label}”${n ? `, clip ${Number(n)}` : ""}`);
    } catch {
      clearClip();
    }
  }

  function pickSample(label) {
    const pool = state.info.samples.filter((s) => s.label === label && s.filename !== state.sample?.filename);
    return loadSample(pool[Math.floor(Math.random() * pool.length)]);
  }

  // ================= predict =================

  function updatePredict() {
    const btn = $("#predict-btn"), hint = $("#predict-hint");
    btn.disabled = !state.clip || state.busy || !state.info;
    btn.textContent = state.busy ? "Listening…" : "Predict";
    hint.hidden = !!state.clip;
  }

  async function predict() {
    if (!state.clip || state.busy) return;
    state.busy = true;
    updatePredict();
    const result = $("#result");
    result.classList.add("is-loading");
    $("#result-error").hidden = true;
    try {
      let res;
      if (state.source === "sample") {
        res = await fetch("/api/predict-sample", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filename: state.sample.filename }) });
      } else {
        const form = new FormData();
        form.append("file", state.clip.wav, "clip.wav");
        res = await fetch("/api/predict", { method: "POST", body: form });
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || "Something went wrong on the server.");
      renderResult(data);
    } catch (err) {
      $("#error-text").textContent = err.message === "Failed to fetch"
        ? "Couldn't reach the model server. Is it still running?"
        : err.message;
      $("#result-error").hidden = false;
    } finally {
      state.busy = false;
      result.classList.remove("is-loading");
      updatePredict();
      if (window.matchMedia("(max-width: 1000px)").matches) result.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }
  $("#predict-btn").addEventListener("click", predict);
  $("#retry-btn").addEventListener("click", predict);

  // ================= result =================

  function renderAnswer(model, r, truth) {
    const { labels, khmer } = state.info;
    $(`#${model}-word`).textContent = khmer[r.label];
    $(`#${model}-en`).textContent = r.label;
    $(`#${model}-conf`).innerHTML = `Confidence <b>${pct(r.scores[r.label])}</b>`;
    $(`#${model}-status`).innerHTML = truth == null ? ""
      : r.label === truth ? `<span class="pill pill--ok">Correct</span>` : `<span class="pill pill--bad">Wrong</span>`;

    const list = $(`#${model}-bars`);
    list.replaceChildren(...labels.map((l) => {
      const li = document.createElement("li");
      li.className = `bar${l === r.label ? " is-top" : ""}`;
      li.innerHTML = `
        <span class="bar__name"><span lang="km">${esc(khmer[l])}</span>${esc(l)}</span>
        <span class="bar__value">${pct(r.scores[l])}</span>
        <span class="bar__track"><span class="bar__fill"></span></span>`;
      return li;
    }));
    requestAnimationFrame(() => requestAnimationFrame(() =>
      list.querySelectorAll(".bar__fill").forEach((f, i) => { f.style.transform = `scaleX(${r.scores[labels[i]]})`; })));
  }

  function renderInputs(values) {
    const svg = $("#svm-inputs");
    svg.replaceChildren();
    // The values are the reducer's outputs, scaled to [0, pi]: bars grow up from the baseline.
    const n = values.length, w = 260, h = 44, base = h - 1, step = w / n, bw = step * 0.62;
    svgEl("line", { x1: 0, x2: w, y1: base, y2: base, stroke: "#333", "stroke-width": 1, "vector-effect": "non-scaling-stroke" }, svg);
    values.forEach((v, i) => {
      const c = (Math.max(0, Math.min(Math.PI, v)) / Math.PI) * (base - 2);
      svgEl("rect", { x: (i * step + (step - bw) / 2).toFixed(2), y: (base - Math.max(1, c)).toFixed(2), width: bw.toFixed(2), height: Math.max(1, c).toFixed(2), fill: "var(--svm)" }, svg);
    });
  }

  function renderAngles(angles) {
    $("#vqc-angles").replaceChildren(...angles.map((a, i) => {
      const li = document.createElement("li");
      li.className = "dial";
      const svg = svgEl("svg", { viewBox: "0 0 56 32", "aria-hidden": "true" });
      svgEl("path", { d: "M5 28 A23 23 0 0 1 51 28", fill: "none", stroke: "#2e2e2e", "stroke-width": 4, "stroke-linecap": "round" }, svg);
      const t = Math.min(Math.max(a, 0), Math.PI), x = 28 - 23 * Math.cos(t), y = 28 - 23 * Math.sin(t);
      svgEl("path", { d: `M5 28 A23 23 0 0 1 ${x.toFixed(2)} ${y.toFixed(2)}`, fill: "none", stroke: "var(--vqc)", "stroke-width": 4, "stroke-linecap": "round" }, svg);
      svgEl("circle", { cx: x.toFixed(2), cy: y.toFixed(2), r: 3.5, fill: "#fff" }, svg);
      li.appendChild(svg);
      const label = document.createElement("span");
      label.innerHTML = `Qubit ${i + 1} · <b>${(a / Math.PI * 180).toFixed(0)}°</b>`;
      li.appendChild(label);
      return li;
    }));
  }

  // The VQC's answer on the exact simulator, the noisy one, and with mitigation.
  const NOISE_MODES = [["vqc", "Ideal"], ["vqc_noisy", "Noisy"], ["vqc_mitigated", "Mitigated"]];

  function renderNoise(data, truth) {
    const { labels, khmer, noise } = state.info;
    $("#noise-shots").textContent = `${noise.shots} shots`;
    $("#noise-sub").textContent = `Gate errors ${pct(noise.gate_1q, 1)} (1 qubit), ${pct(noise.gate_2q)} (2 qubits) · readout ${pct(noise.readout)}`;
    $("#noise-body").replaceChildren(...labels.map((l) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><span lang="km">${esc(khmer[l])}</span>${esc(l)}</td>` + NOISE_MODES.map(([key]) => {
        const r = data[key];
        return `<td class="num${r.label === l ? " is-top" : ""}">${pct(r.scores[l], 1)}</td>`;
      }).join("");
      return tr;
    }));
    $("#noise-answer").innerHTML = `<tr><td>Answer</td>` + NOISE_MODES.map(([key]) => {
      const r = data[key];
      const mark = truth == null ? ""
        : r.label === truth ? `<span class="pill pill--ok">✓</span>` : `<span class="pill pill--bad">✗</span>`;
      return `<td class="num"><span lang="km">${esc(khmer[r.label])}</span>${mark}</td>`;
    }).join("") + `</tr>`;
  }

  function renderResult(data) {
    const truth = data.true_label ?? null;
    $("#result-empty").hidden = true;
    $("#result-body").hidden = false;
    renderAnswer("svm", data.svm, truth);
    renderAnswer("vqc", data.vqc, truth);
    renderInputs(data.svm.inputs);
    renderAngles(data.vqc.angles);
    renderNoise(data, truth);
    const { models } = state.info;
    $("#svm-count").textContent = models.svm.inputs;
    $("#svm-meta").textContent = `${models.svm.detail} · ${data.svm.inference_ms.toFixed(1)} ms. Its confidence is a relative score, not a true probability.`;
    $("#vqc-meta").textContent = `${models.vqc.detail} · ${data.vqc.inference_ms.toFixed(1)} ms. Its confidence is the measured probability.`;

    drawWave(data.envelope, data.speech, data.duration_s);
    setMeta(`${state.clip.label} · word heard from ${data.speech.start_s.toFixed(2)} to ${data.speech.end_s.toFixed(2)} s`);
  }

  // ================= compare =================

  const METRICS = [["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1-score"]];

  function drawChart() {
    const host = $("#metric-chart");
    if (!host.clientWidth) return;
    const ev = state.info.evaluation.calibrated;
    const W = host.clientWidth, narrow = W < 520;
    const H = narrow ? 220 : 250;
    const m = { top: 24, right: 0, bottom: 30, left: 40 };
    const pw = W - m.left - m.right, ph = H - m.top - m.bottom;
    const svg = svgEl("svg", {
      viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": "Scores on the test speaker. " + METRICS.map(([k, l]) => `${l}: classical ${pct(ev.svm[k])}, quantum ${pct(ev.vqc[k])}`).join("; "),
    });
    const y = (v) => m.top + ph - v * ph;
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      svgEl("line", { x1: m.left, x2: W, y1: y(t), y2: y(t), stroke: t === 0 ? "#444" : "#242424", "stroke-width": 1 }, svg);
      svgEl("text", { x: m.left - 10, y: y(t) + 4, "text-anchor": "end", fill: "#949494", "font-size": 12 }, svg).textContent = `${t * 100}%`;
    });
    const groupW = pw / METRICS.length, gap = 6;
    const barW = Math.min(56, (groupW * 0.7 - gap) / 2);
    METRICS.forEach(([key, label], gi) => {
      const cx = m.left + groupW * (gi + 0.5);
      [["svm", "var(--svm)", "Classical"], ["vqc", "var(--vqc)", "Quantum"]].forEach(([model, color, name], bi) => {
        const v = ev[model][key];
        const x = bi === 0 ? cx - gap / 2 - barW : cx + gap / 2;
        const top = y(v), bottom = y(0), r = Math.min(4, (bottom - top) / 2);
        const bar = svgEl("path", {
          d: `M${x},${bottom} V${top + r} Q${x},${top} ${x + r},${top} H${x + barW - r} Q${x + barW},${top} ${x + barW},${top + r} V${bottom} Z`,
          fill: color,
        }, svg);
        svgEl("title", {}, bar).textContent = `${name} ${label}: ${pct(v, 1)}`;
        svgEl("text", { x: x + barW / 2, y: top - 8, "text-anchor": "middle", fill: "#fff", "font-size": narrow ? 11 : 12, "font-weight": 600 }, svg).textContent = pct(v);
      });
      svgEl("text", { x: cx, y: H - 8, "text-anchor": "middle", fill: "#b4b4b4", "font-size": 13 }, svg).textContent = label;
    });
    host.replaceChildren(svg);
  }

  function renderCompare() {
    const { dataset: d, evaluation: e, labels, khmer, models } = state.info;
    const c = e.calibrated, u = e.uncalibrated;
    $("#kpi-svm").textContent = pct(c.svm.accuracy);
    $("#kpi-vqc").textContent = pct(c.vqc.accuracy);
    $("#kpi-clips").textContent = d.test_recordings;

    $("#recall-body").replaceChildren(...labels.map((l) => {
      const a = c.svm.per_class_recall[l], b = c.vqc.per_class_recall[l];
      const n = c.svm.per_class_support[l];
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><span lang="km">${esc(khmer[l])}</span><small>${esc(l)}</small></td>
        <td class="num${a > b ? " is-best" : ""}">${Math.round(a * n)}/${n}</td>
        <td class="num${b > a ? " is-best" : ""}">${Math.round(b * n)}/${n}</td>`;
      return tr;
    }));

    const right = (m) => labels.reduce((sum, l) => sum + Math.round(c[m].per_class_recall[l] * c[m].per_class_support[l]), 0);
    const rs = right("svm"), rv = right("vqc");
    $("#recall-total").innerHTML = `<tr><td>All words</td>
      <td class="num${rs > rv ? " is-best" : ""}">${rs}/${d.test_recordings}</td>
      <td class="num${rv > rs ? " is-best" : ""}">${rv}/${d.test_recordings}</td></tr>`;
    console.assert(rs / d.test_recordings === c.svm.accuracy && rv / d.test_recordings === c.vqc.accuracy, "per-word totals must match accuracy");

    const train = d.recordings - d.test_recordings;
    $("#about-data").innerHTML =
      `<b>The data.</b> Both models trained on ${train} clips from ${d.train_speakers.length} speakers, then were tested on ${d.test_speaker}'s ${d.test_recordings} clips. Holding out a whole speaker shows how they handle a new voice.${d.duplicates_removed ? ` ${d.duplicates_removed} clips that were copies of another take (only louder, quieter or noisier) were left out, so no take counts twice.` : ""}`;
    $("#about-voice").innerHTML =
      `<b>Voice adjustment.</b> Each speaker's clips are adjusted using that speaker's own average sound. Without that adjustment, accuracy on ${d.test_speaker} is ${pct(u.svm.accuracy)} for the classical model and ${pct(u.vqc.accuracy)} for the quantum one.`;
    renderNoiseCard();
    renderSpeakers();
    $("#about-speed").innerHTML =
      `<b>Inputs and speed.</b> Both models read the same ${models.vqc.inputs} values, so neither gets more information: the classical one as numbers, the quantum one as ${models.vqc.inputs} qubit rotations. Both answer in about ${Math.max(c.svm.inference_ms, c.vqc.inference_ms).toFixed(1)} ms per clip, the quantum one on a simulator.`;
  }

  function renderSpeakers() {
    const { all_speakers: a, dataset: d } = state.info;
    if (!a) return;
    const c = a.calibrated, u = a.uncalibrated;
    const others = a.speakers.length - 1;
    const runs = a.vqc_runs > 1 ? `mean of ${a.vqc_runs} runs` : "";
    const held = a.speakers.indexOf(d.test_speaker);
    const stale = held >= 0 && a.n_test[held] !== d.test_recordings
      ? ` It was computed before the newest recordings were added (${d.test_speaker} had ${a.n_test[held]} clips then, ${d.test_recordings} now).` : "";
    $("#speakers-runs").textContent = runs;
    $("#speakers-lead").textContent =
      `Each speaker is held out once: both models train on the other ${others} speakers and are tested on that one. `
      + `This is the fairest overall score; the numbers above are for ${d.test_speaker} only.`
      + (a.vqc_runs > 1 ? ` The quantum score is the mean of ${a.vqc_runs} training runs with different starting weights.` : "")
      + stale;
    const pair = (x, y) => `<td class="num${x > y ? " is-best" : ""}">${pct(x)}</td><td class="num${y > x ? " is-best" : ""}">${pct(y)}</td>`;
    $("#speakers-body").replaceChildren(...a.speakers.map((s, i) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${esc(s)}</td><td class="num">${a.n_test[i]}</td>`
        + pair(c.svm.per_speaker[i], c.vqc.per_speaker[i]) + pair(u.svm.per_speaker[i], u.vqc.per_speaker[i]);
      return tr;
    }));
    $("#speakers-mean").innerHTML = `<tr><td>Average</td><td class="num">${a.n_test.reduce((x, y) => x + y, 0)}</td>`
      + pair(c.svm.mean, c.vqc.mean) + pair(u.svm.mean, u.vqc.mean) + `</tr>`;
    $("#speakers-card").hidden = false;
  }

  function renderNoiseCard() {
    const { dataset: d, evaluation: e, noise } = state.info;
    const c = e.calibrated, u = e.uncalibrated;
    const drop = c.vqc.accuracy - c.vqc_noisy.accuracy;
    const changed = c.vqc_noisy.changed_vs_ideal;
    const sure = `It mostly makes the model less sure: average confidence falls from ${pct(c.vqc.mean_confidence)} to ${pct(c.vqc_noisy.mean_confidence)}, because noise pulls every word toward 25%. `
      + `An answer changes only when two words were almost tied (${changed} of ${d.test_recordings} clips here)`;
    $("#noise-card-lead").textContent =
      `Real quantum computers make errors. The same trained circuit is run again on a simulator that adds them: `
      + `${pct(noise.gate_1q, 1)} error per 1-qubit gate, ${pct(noise.gate_2q)} per 2-qubit gate and ${pct(noise.readout)} per measurement, `
      + `with each clip measured ${noise.shots} times. `
      + sure
      + (Math.abs(drop) < 1e-9 ? `, and none of those changed a right answer into a wrong one, so accuracy stays the same.`
        : drop > 0 ? `, which costs ${pct(drop)} of accuracy.`
        : `; accuracy rose ${pct(-drop)}, which is chance (one clip is ${pct(1 / d.test_recordings)}).`);
    $("#def-noisy").textContent = `The same circuit with hardware-like errors, measured ${noise.shots} times per clip; the most frequent word wins.`;
    const best = Math.max(...NOISE_MODES.map(([k]) => c[k].accuracy));
    $("#noise-card-body").replaceChildren(...NOISE_MODES.map(([key, name]) => {
      const m = c[key], right = Math.round(m.accuracy * d.test_recordings);
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${name}</td>
        <td class="num">${pct(m.mean_confidence)}</td>
        <td class="num">${key === "vqc" ? "—" : `${m.changed_vs_ideal}/${d.test_recordings}`}</td>
        <td class="num">${right}/${d.test_recordings}</td>
        <td class="num${m.accuracy === best ? " is-best" : ""}">${pct(m.accuracy)}</td>
        <td class="num">${pct(u[key].accuracy)}</td>`;
      return tr;
    }));
  }

  // ================= boot =================

  async function boot() {
    showView();
    try {
      const res = await fetch("/api/info");
      if (!res.ok) throw new Error();
      state.info = await res.json();
    } catch {
      $("#predict-hint").textContent = "Couldn't reach the model server. Start it with: uv run python -m web.server";
      return;
    }
    buildSampleButtons();
    renderCompare();
    updatePredict();
    showView();

    // Redraw only when the width changes: the chart sets its own height, and
    // reacting to that (or to a scrollbar it causes) would loop forever.
    let raf, lastWidth = 0;
    new ResizeObserver(([entry]) => {
      const width = Math.round(entry.contentRect.width);
      if (!width || Math.abs(width - lastWidth) < 24) return;
      lastWidth = width;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(drawChart);
    }).observe($("#metric-chart"));

    // Deep link: /?sample=speaker_004_go_001.wav opens that clip and predicts it.
    const linked = new URLSearchParams(location.search).get("sample");
    const sample = state.info.samples.find((s) => s.filename === linked);
    if (sample) {
      selectSource("sample");
      await loadSample(sample);
      await predict();
    }
  }

  boot();
})();
