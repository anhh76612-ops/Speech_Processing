// Giao diện chính: dựng khuôn hợp với màn hình rồi nối thiết kế với API.
import { describe, record } from "./audio.js";
import { Bubbles } from "./bubbles.js";
import { Cards } from "./cards.js";
import { setupTheme } from "./theme.js";

// Khoảng cách riêng của từng bản, lấy từ thiết kế.
// Tốc độ bong bóng tính bằng px mỗi giây, nhanh hơn thiết kế để không giống quay chậm.
const LAYOUTS = {
  desktop: {
    sweep: true, slide: 44, barStep: 9, barHeights: [16, 90],
    speechBadge: "Giọng nói tiếng Việt",
    bubbles: { edge: 16, speed: { start: 62, min: 42, max: 105, sway: 80 } },
    cards: {
      holdWires: true, plugReach: 54, plugSway: 0.06, throwSpeed: 26, hang: 16,
      topPlug: 47, topLift: 2, topCord: 18, sideGap: 7, sidePlug: 74, sideCord: 52,
      dragSag: 54, bendFrom: 85, bendSag: 56, curveSag: 68, restTop: [14, 6, -4], restSide: [18, 14, 8],
      centralGap: 12, cardGap: 10, wallGap: 16, wallBounce: 2.2, cardBounce: 2.8,
    },
  },
  phone: {
    sweep: false, slide: 32, barStep: 7.5, barHeights: [14, 70],
    speechBadge: "Giọng nói",
    bubbles: { edge: 10, speed: { start: 42, min: 30, max: 72, sway: 52 } },
    cards: {
      holdWires: false, plugReach: 44, plugSway: 0.08, throwSpeed: 24, hang: 14,
      topPlug: 36, topLift: 3, topCord: 14, sideGap: 6, sidePlug: 46, sideCord: 30,
      dragSag: 40, bendFrom: 65, bendSag: 42, curveSag: 48, restTop: [12, 4, -4], restSide: [14, 10, 6],
      centralGap: 8, cardGap: 8, wallGap: 10, wallBounce: 2, cardBounce: 2.4,
    },
  },
};
const BARS = 48;
// Rời trang chính sau khi bong bóng được bấm đã rách gần hết.
const LEAVE_MS = 260;

const body = document.body;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const wide = matchMedia("(min-width: 768px)");
const options = { voices: {}, record_seconds: 60, max_characters: 1000 };

// Dữ liệu sống ngoài khuôn, nên đổi bề ngang cửa sổ không làm mất bản ghi.
const state = {
  recordings: [], index: 0, mode: "text", voice: null, pitch: 1, speed: 1,
  connected: { asr: false, sound: false, tts: false },
  recorder: null,  // { stop, startedAt } khi đang ghi
};
const player = new Audio();
let playing = null;  // { recording, kind: "record" | "speech" } của tệp đang nạp trong player
let view = null;

const current = () => state.recordings[state.index];
const clock = (seconds) => [seconds / 60, seconds % 60].map((n) => String(Math.floor(n)).padStart(2, "0")).join(":");
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let noticeTimer;
function notify(text) {
  const notice = document.querySelector("#notice");
  notice.textContent = text;
  notice.classList.add("is-open");
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => notice.classList.remove("is-open"), 4200);
}

async function request(url, init) {
  const response = await fetch(url, init).catch(() => {
    throw new Error("Không kết nối được máy chủ. Hãy kiểm tra uvicorn còn chạy không.");
  });
  if (response.ok) return response;
  const { detail } = await response.json().catch(() => ({}));
  throw new Error(typeof detail === "string" ? detail : "Yêu cầu không hợp lệ");
}

function upload(url, blob) {
  const form = new FormData();
  form.append("file", blob, "audio.wav");
  return request(url, { method: "POST", body: form });
}

// ---- Bản ghi ----

function addRecording(fields) {
  const recording = { createdAt: new Date(), transcript: "", audio: null, duration: 0, levels: null,
                      progress: 0, voiced: {}, ...fields };
  state.recordings.unshift(recording);
  state.index = 0;
  return recording;
}

async function setAudio(recording, blob) {
  recording.audio = blob;
  // Tệp trình duyệt không giải mã được vẫn gửi lên máy chủ được, chỉ thiếu dạng sóng.
  Object.assign(recording, await describe(blob, BARS).catch(() => ({ duration: 0, levels: null })));
}

/** Nhận dạng và phân loại cùng lúc; phần nào xong trước hiện trước. */
async function analyze(recording) {
  recording.busy = true;
  view.show();
  const errors = new Set();
  await Promise.all([
    upload("/api/recognize", recording.audio).then((r) => r.json()).then((result) => {
      recording.recognized = result;
      if (!recording.transcript && result.neural) recording.transcript = result.neural[0].toUpperCase() + result.neural.slice(1);
      view.show();
    }).catch((error) => errors.add(error.message)),
    upload("/api/classify", recording.audio).then((r) => r.json()).then((result) => {
      recording.sound = result;
      view.show();
    }).catch((error) => errors.add(error.message)),
  ]);
  recording.busy = false;
  recording.failed = errors.size > 0;
  view.show();
  if (errors.size) notify([...errors].join(". "));
}

async function openAudio(blob, name, source) {
  const recording = addRecording({ name, source });
  await setAudio(recording, blob);
  await analyze(recording);
}

// ---- Nghe ----

const synthesized = (text) => request("/api/synthesize", {
  method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text, voice: state.voice ?? undefined, pitch: state.pitch, speed: state.speed }),
}).then((response) => response.blob());

/** Tệp nghe được của bản ghi: giữ nguyên, hoặc đã đổi giọng khi thẻ Đổi giọng đang cắm. */
async function audioOf(recording) {
  const { pitch, speed } = state;
  if (recording.source === "text") {
    const text = recording.transcript.trim(), key = JSON.stringify([text, state.voice, pitch, speed]);
    if (!text) throw new Error("Hãy nhập câu cần đọc.");
    if (recording.key !== key) {
      await setAudio(recording, await synthesized(text));
      recording.key = key;
      view.show();
    }
    return recording.audio;
  }
  if (!state.connected.tts || (pitch === 1 && speed === 1)) return recording.audio;
  return recording.voiced[`${pitch} ${speed}`] ??=
    await (await upload(`/api/vocode?pitch=${pitch}&speed=${speed}`, recording.audio)).blob();
}

function load(blob, target) {
  URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(blob);
  playing = { ...target, blob };
}

async function busy(button, work) {
  if (button.getAttribute("aria-busy") === "true") return;
  button.setAttribute("aria-busy", "true");
  try { await work(); }
  catch (error) { notify(error.message); }
  finally { button.removeAttribute("aria-busy"); view.showPlayer(); }
}

async function playRecording() {
  const recording = current(), blob = await audioOf(recording);
  if (current() !== recording) return;
  if (playing?.blob !== blob || playing.kind !== "record") {
    load(blob, { recording, kind: "record" });
    await new Promise((resolve, reject) => {
      player.onloadedmetadata = resolve;
      player.onerror = () => reject(new Error("Trình duyệt không phát được tệp này."));
    });
  }
  const from = recording.progress >= 0.995 ? 0 : recording.progress;
  if (Number.isFinite(player.duration)) player.currentTime = from * player.duration;
  await player.play();
}

async function readAloud() {
  const recording = current(), text = recording.transcript.trim();
  if (recording.source === "text") { await playRecording(); return; }
  if (!text) throw new Error("Chưa có văn bản để đọc.");
  load(await synthesized(text), { recording, kind: "speech" });
  await player.play();
}

function stopPlaying() {
  player.pause();
  playing = null;
}

function save(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

// ---- Khuôn giao diện ----

function mount(name) {
  const layout = LAYOUTS[name], root = document.querySelector("#app");
  const controller = new AbortController(), { signal } = controller;
  root.replaceChildren(document.querySelector(`template#${name}`).content.cloneNode(true));
  const $ = (selector) => root.querySelector(selector);
  const on = (target, type, listener) => target.addEventListener(type, listener, { signal });

  const mic = $("#mic-button"), wrapper = $("#voice-control-wrapper"), timer = $("#recording-timer");
  const card = $("#active-record-card"), addCard = $("#add-record-card"), editor = $("#transcript-editor");
  const playButton = $("#quick-play-btn"), readButton = $("#quick-tts-btn");
  const popovers = [];
  const cardAt = (index) => (index < 0 || index >= state.recordings.length ? addCard : card);
  let sliding = null;

  // -- Bong bóng và giao diện sáng tối --

  const canvas = $(".bubble-canvas"), title = $(".title-display-font"), dock = $(".upload-dock");
  const obstacles = () => {
    const box = canvas.getBoundingClientRect(), round = mic.getBoundingClientRect();
    const rectangle = (element) => {
      const { left, right, top, bottom } = element.getBoundingClientRect();
      return { left: left - box.left, right: right - box.left, top: top - box.top, bottom: bottom - box.top };
    };
    return [rectangle(title), rectangle(dock),
            { x: round.left + round.width / 2 - box.left, y: round.top + round.height / 2 - box.top, radius: round.width / 2 }];
  };
  let bubbles;
  const isDark = setupTheme(root, { sweep: layout.sweep, still, bubbles: () => bubbles, signal });
  bubbles = new Bubbles($("#feature-bubbles-stage"), canvas, { ...layout.bubbles, obstacles, isDark, still, signal });
  on($("#theme-toggle-btn"), "click", () => bubbles.draw());

  // -- Thẻ nổi và dây --

  const cards = new Cards(root, {
    size: layout.cards, connected: state.connected, signal,
    central: () => (card.hidden ? addCard : card), sliding: () => sliding !== null,
    onConnect: (key) => { if (key === "tts") changeVoice(); },
  });
  const plugIn = (only) => Object.keys(state.connected).forEach((key) => cards.connect(key, key === only));

  // Đang nghe mà đổi giọng thì nghe tiếp từ chỗ đó bằng giọng mới.
  function changeVoice() {
    if (playing?.kind === "record" && !player.paused) busy(playButton, playRecording);
  }

  for (const [key, id] of [["pitch", "#pitch"], ["speed", "#speed"]]) {
    const slider = $(`${id}-slider`), value = $(`${id}-val`);
    const show = () => { value.textContent = `${state[key].toFixed(2)}x`; };
    slider.value = state[key];
    show();
    on(slider, "input", () => { state[key] = Number(slider.value); show(); });
    on(slider, "change", () => {
      if (state.connected.tts) changeVoice();
      else cards.connect("tts", true);
    });
  }

  on($("#voice-btn"), "click", () => {
    const names = Object.keys(options.voices);
    if (!names.length) return;
    state.voice = names[(names.indexOf(state.voice) + 1) % names.length];
    showOptions();
    if (current()?.source === "text") changeVoice();
  });

  function showOptions() {
    const label = options.voices[state.voice];
    if (label) {
      $("#voice-name").textContent = label.split(/[(,]/)[0].trim();
      $("#voice-btn").title = `${label}. Bấm để đổi giọng đọc.`;
    }
    const wer = $("#asr-wer");
    if (wer && options.wer) {
      wer.textContent = `WER ${(options.wer * 100).toLocaleString("vi", { maximumFractionDigits: 1 })}%`;
      wer.title = "Tỷ lệ từ sai của Zipformer trên bản ghi giọng thật (results/tts.json)";
    }
    editor.maxLength = options.max_characters;
  }

  // -- Thẻ bản ghi --

  const asrIntro = $("#asr-result").textContent, soundTitle = $("#sound-result"), soundIntro = soundTitle.textContent;
  const track = $("#waveform-scrub-track"), viewport = $("#waveform-scrub-viewport");
  const bars = Array.from({ length: BARS }, () => {
    const bar = document.createElement("span");
    bar.className = "scrub-bar";
    track.append(bar);
    return bar;
  });
  const trackWidth = (BARS - 1) * layout.barStep;

  function badge({ source, name: file, sound, busy: working, failed }) {
    if (source === "text") return "Văn bản cần đọc";
    if (sound) return sound.speech ? `${layout.speechBadge} · ${sound.shares.voice}%` : sound.label[0].toUpperCase() + sound.label.slice(1);
    if (working) return "Đang nhận dạng…";
    return failed ? "Chưa xử lý được" : file;
  }

  function placeholder({ source, busy: working, failed }) {
    if (source === "text") return "Nhập câu cần đọc…";
    if (failed) return "Chưa nhận dạng được bản ghi này";
    return working ? "Đang nghe bản ghi…" : "Không nghe ra câu nào";
  }

  function show() {
    const recording = current();
    body.classList.toggle("has-recordings", state.recordings.length > 0);
    card.hidden = !recording;
    addCard.hidden = Boolean(recording);
    showCards(recording);
    showList();
    if (!recording) return;
    $("#summary-badge-text").textContent = badge(recording);
    $("#summary-duration").textContent = clock(Math.round(recording.duration));
    $("#record-counter").textContent = `${state.index + 1} / ${state.recordings.length}`;
    if (editor.value !== recording.transcript) editor.value = recording.transcript;
    editor.placeholder = placeholder(recording);
    const [low, high] = layout.barHeights;
    bars.forEach((bar, i) => { bar.style.height = `${low + (high - low) * (recording.levels?.[i] ?? 0)}px`; });
    showProgress();
    showPlayer();
  }

  function showCards(recording) {
    const heard = recording?.recognized, sound = recording?.sound;
    const asr = $("#asr-result");
    asr.textContent = heard
      ? `Khẩu lệnh: ${heard.command ? `“${heard.command}”` : "không khớp"}. HMM nghe: “${heard.hmm || "không rõ"}”.`
      : asrIntro;
    asr.title = heard ? asr.textContent : "";
    const label = sound && (sound.speech ? "tiếng người nói" : sound.label);
    soundTitle.textContent = label ? label[0].toUpperCase() + label.slice(1) : soundIntro;
    soundTitle.hidden = !soundTitle.textContent.trim();
    soundTitle.title = sound && !sound.speech ? `Gần nhất: ${sound.candidates.join(", ")}` : "";
    for (const part of ["voice", "noise", "animal"]) {
      if (!$(`#stat-${part}`)) continue;  // bản điện thoại không có dòng động vật
      const share = sound?.shares[part];
      $(`#stat-${part}`).textContent = share === undefined ? "–" : `${share}%`;
      $(`#bar-${part}`).style.width = `${share ?? 0}%`;
    }
  }

  function showProgress() {
    const { progress, duration } = current() ?? { progress: 0, duration: 0 };
    track.style.transform = `translateX(${(-progress * trackWidth).toFixed(1)}px)`;
    const passed = Math.round(progress * (BARS - 1));
    bars.forEach((bar, i) => bar.classList.toggle("is-passed", i <= passed));
    viewport.setAttribute("aria-valuenow", String(Math.round(progress * 100)));
    $("#scrub-time-readout").textContent = `${clock(progress * duration)} / ${clock(Math.round(duration))}`;
  }

  function showPlayer() {
    const active = !player.paused && playing?.recording === current() ? playing?.kind : null;
    $("#quick-play-icon").textContent = active === "record" ? "pause" : "play_arrow";
    readButton.firstElementChild.textContent = active === "speech" ? "pause" : "volume_up";
    const label = active === "record" ? "Tạm dừng" : "Nghe lại";
    playButton.setAttribute("aria-label", label);
    playButton.title = label;
  }

  function seek(progress) {
    const recording = current();
    recording.progress = Math.max(0, Math.min(1, progress));
    if (playing?.kind === "record" && playing.recording === recording && Number.isFinite(player.duration)) {
      player.currentTime = recording.progress * player.duration;
    }
    showProgress();
  }

  on(editor, "input", () => { if (current()) current().transcript = editor.value; });
  on(playButton, "click", () => {
    if (!player.paused && playing?.kind === "record") player.pause();
    else busy(playButton, playRecording);
  });
  on(readButton, "click", () => {
    if (!player.paused && playing?.kind === "speech") player.pause();
    else busy(readButton, readAloud);
  });

  function setMode(mode) {
    state.mode = mode;
    $("#summary-mode-toggle").dataset.mode = $("#summary-view-stage").dataset.view = mode;
    $("#mode-text-btn").setAttribute("aria-pressed", String(mode === "text"));
    $("#mode-wave-btn").setAttribute("aria-pressed", String(mode === "waveform"));
  }
  on($("#mode-text-btn"), "click", () => setMode("text"));
  on($("#mode-wave-btn"), "click", () => setMode("waveform"));

  let scrub = null;
  on(viewport, "pointerdown", (event) => {
    scrub = [event.clientX, current().progress];
    viewport.classList.add("is-dragging");
    viewport.setPointerCapture(event.pointerId);
  });
  on(viewport, "pointermove", (event) => { if (scrub) seek(scrub[1] - (event.clientX - scrub[0]) / trackWidth); });
  for (const type of ["pointerup", "pointercancel"]) {
    on(viewport, type, () => { scrub = null; viewport.classList.remove("is-dragging"); });
  }
  on(viewport, "keydown", (event) => {
    const step = { ArrowLeft: -0.05, ArrowRight: 0.05 }[event.key];
    if (!step) return;
    event.preventDefault();
    seek(current().progress + step);
  });

  /** Chuyển bản ghi theo ba nhịp: thu nhỏ, trượt ngang, phóng lại như cũ. */
  async function slideTo(index) {
    closePopovers();
    if (index === state.index || !state.recordings.length || index < -1 || index > state.recordings.length) return;
    stopPlaying();
    sliding?.cancel();
    const outX = (index > state.index ? -1 : 1) * layout.slide, leaving = cardAt(state.index);
    const beat = async (element, frames, duration, easing) => {
      const animation = element.animate(frames, { duration: still ? 1 : duration, easing, fill: "forwards" });
      const previous = sliding;
      sliding = animation;
      previous?.cancel();
      await animation.finished;
    };
    const pose = (x, scale, opacity) => ({ transform: `translateX(${x}px) scale(${scale})`, opacity });
    try {
      await beat(leaving, [pose(0, 1, 1), pose(0, 0.93, 0.96)], 140, "cubic-bezier(0.4, 0, 0.2, 1)");
      await beat(leaving, [pose(0, 0.93, 0.96), pose(outX, 0.93, 0)], 150, "cubic-bezier(0.4, 0, 1, 1)");
      state.index = index;
      show();
      const arriving = cardAt(index);
      await beat(arriving, [pose(-outX, 0.93, 0), pose(0, 0.93, 0.94)], 180, "cubic-bezier(0, 0, 0.2, 1)");
      await beat(arriving, [pose(0, 0.93, 0.94), pose(0, 1, 1)], 190, "cubic-bezier(0.22, 1, 0.36, 1)");
      sliding.cancel();
      sliding = null;
    } catch (error) {
      if (error.name !== "AbortError") throw error;  // bị một lần chuyển khác thay thế
    }
  }
  on($("#prev-record-btn"), "click", () => slideTo(Math.max(-1, state.index - 1)));
  on($("#next-record-btn"), "click", () => slideTo(Math.min(state.recordings.length, state.index + 1)));
  on($("#big-plus-btn"), "click", () => mic.click());

  // -- Các bảng nổi --

  function popover(button, panel, { open } = {}) {
    const set = (shown) => {
      panel.classList.toggle("is-open", shown);
      panel.setAttribute("aria-hidden", String(!shown));
      button.setAttribute("aria-expanded", String(shown));
    };
    popovers.push(() => set(false));
    on(button, "click", (event) => {
      event.stopPropagation();
      const shown = !panel.classList.contains("is-open");
      closePopovers();
      if (shown) open?.();
      set(shown);
    });
    on(panel, "click", (event) => event.stopPropagation());
    set(false);
  }
  const closePopovers = () => popovers.forEach((close) => close());
  on(document, "click", closePopovers);
  on(document, "keydown", (event) => { if (event.key === "Escape") closePopovers(); });

  const list = $("#record-list-panel"), rows = $("#record-list-items");
  function placeList() {
    const { left, top, width, height } = (card.hidden ? addCard : card).getBoundingClientRect();
    for (const [side, value] of Object.entries({ left, top, width, height })) list.style[side] = `${Math.round(value)}px`;
  }
  function showList() {
    rows.replaceChildren(...state.recordings.map((recording, index) => {
      const row = document.querySelector("template#record-row").content.firstElementChild.cloneNode(true);
      row.classList.toggle("is-active", index === state.index);
      row.querySelector("[data-icon]").textContent = { mic: "mic", upload: "upload_file", text: "notes" }[recording.source];
      row.querySelector("[data-name]").textContent = recording.name;
      row.querySelector("[data-time]").textContent = clock(recording.createdAt.getHours() * 60 + recording.createdAt.getMinutes());
      row.addEventListener("click", () => slideTo(index));
      return row;
    }));
  }
  popover($("#record-list-btn"), list, { open: placeList });
  on($("#record-list-close"), "click", closePopovers);
  on(window, "resize", placeList);

  const features = $("#feature-popover");
  popover($("#feature-menu-btn"), features);
  for (const link of features.querySelectorAll("a")) {
    on(link, "click", (event) => {
      event.preventDefault();
      cards.connect(link.hash.replace("#detail-", ""), true);
      closePopovers();
    });
  }

  popover($("#share-record-btn"), $("#record-share-popover"));
  const share = {
    link: async () => { await navigator.clipboard.writeText(location.href); return "Đã sao chép liên kết"; },
    copy: async () => { await navigator.clipboard.writeText(current().transcript); return "Đã sao chép nội dung"; },
    audio: async () => { save(await audioOf(current()), `${fileName(current())}.wav`); return "Đã tải tệp .wav"; },
    text: async () => {
      save(new Blob([current().transcript], { type: "text/plain;charset=utf-8" }), `${fileName(current())}.txt`);
      return "Đã tải tệp .txt";
    },
  };
  const fileName = (recording) => recording.name.replace(/\.\w{2,4}$/, "").replace(/[\\/:*?"<>|#]+/g, "").trim();
  for (const item of root.querySelectorAll(".record-share-item")) {
    const label = item.querySelector("span:last-child"), text = label.textContent;
    on(item, "click", async () => {
      try { label.textContent = await share[item.dataset.shareAction](); }
      catch (error) { notify(error.message); return; }
      await pause(900);
      label.textContent = text;
      closePopovers();
    });
  }

  // -- Chuyển giữa trang chính và trang bản ghi --

  function openRecordings() {
    body.classList.add("has-recorded");
    show();
  }

  async function newText() {
    if (current()?.source !== "text" || current().transcript) {
      const count = state.recordings.filter((recording) => recording.source === "text").length;
      addRecording({ name: `Văn bản #${count + 1}`, source: "text" });
    }
    setMode("text");
    openRecordings();
    await pause(still ? 0 : LEAVE_MS);
    editor.focus({ preventScroll: true });
  }

  let leaving = false;
  /** Vỡ hết bong bóng, bắt đầu từ cái được bấm nếu có, rồi mới mở trang bản ghi. */
  async function leaveHome(open, bubble, event) {
    if (leaving) return;
    leaving = true;
    bubbles.popAll(bubble, event?.clientX, event?.clientY);
    await pause(still ? 0 : LEAVE_MS);
    leaving = false;
    if (!signal.aborted && !state.recorder) open();
  }

  for (const bubble of root.querySelectorAll(".liquid-bubble")) {
    on(bubble, "click", (event) => leaveHome(() => {
      plugIn(bubble.dataset.targetCard);
      if ("newText" in bubble.dataset) newText();
      else openRecordings();
    }, bubble, event));
  }
  on($("#open-records-btn"), "click", () => leaveHome(openRecordings));

  on($("#back-home-btn"), "click", () => {
    closePopovers();
    stopPlaying();
    body.classList.remove("has-recorded");
    bubbles.inflate();
  });

  // -- Ghi âm và tải tệp --

  let ticking;
  function showRecording() {
    const active = Boolean(state.recorder);
    wrapper.classList.toggle("is-listening", active);
    body.classList.toggle("is-recording-now", active);
    mic.setAttribute("aria-pressed", String(active));
    mic.setAttribute("aria-label", active ? "Dừng ghi âm giọng nói" : "Bắt đầu ghi âm giọng nói");
    clearInterval(ticking);
    timer.textContent = "00:00";
    if (!active) return;
    const tick = () => {
      const seconds = (performance.now() - state.recorder.startedAt) / 1000;
      timer.textContent = clock(seconds);
      if (seconds >= options.record_seconds) stopRecording();
    };
    tick();
    ticking = setInterval(tick, 200);
  }

  async function startRecording() {
    closePopovers();
    stopPlaying();
    if (!navigator.mediaDevices) { notify("Trình duyệt chỉ cho dùng micro ở localhost hoặc https."); return; }
    try {
      // Thẻ Phân loại âm thanh đang cắm thì giữ nguyên tạp âm để phân loại.
      const stop = await record({ clean: !state.connected.sound });
      state.recorder = { stop, startedAt: performance.now() };
    } catch {
      notify("Không dùng được micro. Hãy cấp quyền micro cho trang, hoặc tải tệp lên.");
      return;
    }
    if (!body.classList.contains("has-recorded")) bubbles.popAll();
    view.showRecording();
  }

  function stopRecording() {
    const { stop } = state.recorder;
    state.recorder = null;
    const count = state.recordings.filter((recording) => recording.source === "mic").length;
    const opened = openAudio(stop(), `Ghi âm #${count + 1}`, "mic");
    view.showRecording();
    body.classList.add("has-recorded");
    return opened;
  }

  let asking = false;
  on(mic, "click", async () => {
    if (asking) return;
    if (state.recorder) { stopRecording(); return; }
    asking = true;
    await startRecording();
    asking = false;
  });

  const input = $("#audio-file-input");
  on($("#upload-audio-btn"), "click", () => input.click());
  on(input, "change", () => {
    const [file] = input.files;
    input.value = "";
    if (!file) return;
    closePopovers();
    stopPlaying();
    if (!body.classList.contains("has-recorded")) bubbles.popAll();
    openAudio(file, file.name, "upload");
    body.classList.add("has-recorded");
  });

  signal.addEventListener("abort", () => { clearInterval(ticking); stopPlaying(); });
  view = { show, showPlayer, showProgress, showOptions, showRecording, unmount: () => controller.abort() };
  setMode(state.mode);
  showOptions();
  show();
  showRecording();
  if (!body.classList.contains("has-recorded") && !state.recorder) bubbles.inflate();
}

function followPlayer() {
  if (playing?.kind === "record" && !player.paused && Number.isFinite(player.duration)) {
    playing.recording.progress = player.currentTime / player.duration;
    view.showProgress();
    requestAnimationFrame(followPlayer);
  }
}
player.addEventListener("play", () => { view.showPlayer(); followPlayer(); });
player.addEventListener("pause", () => view.showPlayer());
player.addEventListener("ended", () => {
  if (playing?.kind === "record") playing.recording.progress = 0;
  view.showProgress();
  view.showPlayer();
});

const mountForWidth = () => { view?.unmount(); mount(wide.matches ? "desktop" : "phone"); };
wide.addEventListener("change", mountForWidth);
mountForWidth();

request("/api/options").then((response) => response.json()).then((loaded) => {
  Object.assign(options, loaded);
  [state.voice] = Object.keys(options.voices);
  view.showOptions();
}).catch((error) => notify(error.message));
