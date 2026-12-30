// Giao diện chính: dựng khuôn hợp với màn hình rồi nối thiết kế với API.
import { connectPitch, describe, record } from "./audio.js";
import { endpoints, showResults } from "./analysis.js";
import { Bubbles } from "./bubbles.js";
import { Cards } from "./cards.js";
import { Guide } from "./guide.js";
import { setupTheme } from "./theme.js";
import { setupTooltip } from "./tooltip.js";

// Khoảng cách riêng của từng bản, lấy từ thiết kế.
// Tốc độ bong bóng tính bằng px mỗi giây, nhanh hơn thiết kế để không giống quay chậm.
const LAYOUTS = {
  desktop: {
    sweep: true, slide: 44, barStep: 9, barHeights: [16, 90],
    speechBadge: "Giọng nói tiếng Việt",
    bubbles: { edge: 16, speed: { start: 62, min: 42, max: 105, sway: 80 } },
    menu: { edge: 12, wobble: 0.5, speed: { start: 40, min: 24, max: 62, sway: 44 } },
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
    menu: { edge: 6, wobble: 0.5, speed: { start: 26, min: 15, max: 42, sway: 28 } },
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
// Trang bản ghi hiện xong thì mới thả bong bóng chức năng và bắt đầu hướng dẫn.
const ARRIVE_MS = 700;
const MENU_BACK_SECONDS = 3;  // đóng danh sách chức năng bao lâu thì bong bóng hiện lại
const MENU_SHY = 44;          // px; bong bóng chức năng bắt đầu né các thẻ từ khoảng cách này
// Bộ gõ tiếng Việt có lúc xoá hết chữ rồi gõ lại, nên phải trống đủ lâu mới coi là người dùng xoá.
const EMPTY_MS = 350;
const NAMED_SHARE = 5;  // %; nhiễu hoặc động vật chiếm từ chừng này trở lên mới ghi rõ là tiếng gì

const body = document.body;
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const wide = matchMedia("(min-width: 768px)");
const options = { voices: {}, record_seconds: 60, max_characters: 1000 };

// Dữ liệu sống ngoài khuôn, nên đổi bề ngang cửa sổ không làm mất bản ghi.
const requestedMode = new URLSearchParams(location.search).get("mode");
const state = {
  analysis: Object.hasOwn(endpoints, requestedMode) ? requestedMode : "auto",
  recordings: [], index: 0, mode: "text", listKind: "recorded",
  draft: null,  // văn bản đang nhập, chưa thành bản ghi; nằm ở chỗ thẻ dấu cộng, tức index ngoài danh sách
  voice: null, pitch: 1, speed: 1,
  connected: { asr: false, sound: false, tts: false },
  recorder: null,
};
const player = new Audio();
player.preservesPitch = true;
let playing = null;  // { recording, kind: "record" | "speech" } của tệp đang nạp trong player
let pitchReady, setPitch, pitchNoticeShown = false;
let view = null;
let askingForMic = false;

const current = () => state.recordings[state.index] ?? state.draft;
const kindOf = ({ source }) => (source === "text" ? "spoken" : "recorded");
/** Chữ trong ô đã khác nội dung gốc, tức là khác với câu nghe được trong bản ghi. */
const edited = ({ transcript, original }) => Boolean(transcript.trim()) && transcript.trim() !== original.trim();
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

function upload(url, blob, signal) {
  const form = new FormData();
  form.append("file", blob, "audio.wav");
  return request(url, { method: "POST", body: form, signal });
}

// ---- Bản ghi ----

/** `transcript` là chữ trong ô, sửa được. `original` là câu nhận dạng được, hoặc câu đã đọc thành tiếng. */
const makeRecording = (fields) => ({ transcript: "", original: "", audio: null, duration: 0, levels: null,
                                     progress: 0, voiced: {}, results: {}, ...fields });

function addRecording(recording) {
  const prefix = { mic: "Ghi âm", text: "Giọng tạo" }[recording.source];
  recording.name ??= `${prefix} #${state.recordings.filter(({ source }) => source === recording.source).length + 1}`;
  recording.createdAt = new Date();
  state.recordings.unshift(recording);
  state.index = 0;
  return recording;
}

async function setAudio(recording, blob) {
  recording.audio = blob;
  // Tệp trình duyệt không giải mã được vẫn gửi lên máy chủ được, chỉ thiếu dạng sóng.
  Object.assign(recording, await describe(blob, BARS).catch(() => ({ duration: 0, levels: null })));
}

const picture = (key) => `static/sounds/${key}.svg`;
const capital = (text) => text[0].toUpperCase() + text.slice(1);
/** Tiếng động trong bản ghi không có lời nói, hoặc null khi có người nói. */
const soundOnly = (recording) => (recording.sound && !recording.sound.speech ? recording.sound : null);
/** Tên tiếng động để hiện ra: nói "có thể" khi bộ phân loại không chắc. */
const soundName = ({ key, label, sure }) => (!key ? capital(label) : sure ? `Tiếng ${label}` : `Có thể là tiếng ${label}`);

async function analyze(recording, mode) {
  recording.busy = true;
  recording.analysis = mode;
  recording.failed = false;
  recording.sound = null;
  view.show();
  try {
    if (!recording.results[mode]) {
      const response = await upload(endpoints[mode], recording.audio);
      recording.results[mode] = await response.json();
    }
    const result = recording.results[mode];
    if (mode === "general") recording.sound = result;
    if (mode === "auto") {
      recording.recognized = result.recognized;
      const text = result.recognized?.neural || (result.recognized && recording.original);
      recording.original = text ? capital(text) : "";
      if (!recording.userEdited) recording.transcript = recording.original;
    }
  } catch (error) {
    recording.failed = true;
    notify(error.message);
  } finally {
    delete recording.preview;
    recording.busy = false;
    view.show();
    if (recording === current()) view.openResults(!recording.failed && body.classList.contains("has-recorded"));
  }
}

async function processAudio(recording, blob) {
  const mode = state.analysis;
  recording.busy = true;
  await setAudio(recording, blob);
  await analyze(recording, mode);
}

// ---- Nghe ----

const synthesized = (text, { pitch = 1, speed = 1 } = {}) => request("/api/synthesize", {
  method: "POST", headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text, voice: state.voice ?? undefined, pitch, speed }),
}).then((response) => response.blob());

async function audioOf(recording) {
  const voice = state.voice;
  if (recording.source === "text" && recording.renderedVoice !== voice) {
    await setAudio(recording, await synthesized(recording.original));
    recording.renderedVoice = voice;
    view.show();
  }
  return recording.audio;
}

async function vocoded(recording, pitch, speed) {
  return recording.voiced[`${pitch} ${speed}`] ??=
    await (await upload(`/api/vocode?pitch=${pitch}&speed=${speed}`, recording.audio)).blob();
}

async function downloadAudio(recording) {
  const { pitch, speed } = state;
  if (pitch === 1 && speed === 1) return audioOf(recording);
  if (recording.source === "text") return synthesized(recording.original, { pitch, speed });
  return state.connected.tts ? vocoded(recording, pitch, speed) : recording.audio;
}

function updatePlayback() {
  if (!playing) return;
  const enabled = playing.kind === "speech" || playing.recording.source === "text" || state.connected.tts;
  player.playbackRate = enabled ? state.speed : 1;
  const pitch = enabled ? state.pitch : 1;
  setPitch?.(pitch);
  if (pitch !== 1 && setPitch === null && !pitchNoticeShown) {
    pitchNoticeShown = true;
    notify("Chỉnh cao độ khi phát cần trình duyệt hỗ trợ AudioWorklet trên localhost hoặc HTTPS.");
  }
}

function load(blob, target) {
  URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(blob);
  playing = { ...target, blob };
}

async function busy(button, work) {
  if (button.getAttribute("aria-busy") === "true") return;
  button.setAttribute("aria-busy", "true");
  pitchReady ??= connectPitch(player).then((changePitch) => { setPitch = changePitch; }).catch(() => { setPitch = null; });
  try { await work(); }
  catch (error) { notify(error.message); }
  finally { button.removeAttribute("aria-busy"); view.showPlayer(); }
}

async function play() {
  await pitchReady;
  if (playing?.recording !== current()) return;
  updatePlayback();
  await player.play();
}

async function playRecording() {
  const recording = current();
  const blob = recording.source === "upload" && !recording.levels && state.connected.tts
    ? await vocoded(recording, 1, 1) : await audioOf(recording);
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
  await play();
}

async function readAloud() {
  const recording = current(), text = recording.transcript.trim();
  if (recording.source === "text" && !edited(recording)) { await playRecording(); return; }
  if (!text) throw new Error("Chưa có văn bản để đọc.");
  const blob = await synthesized(text);
  if (current() !== recording) return;
  load(blob, { recording, kind: "speech" });
  await play();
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

  $(".liquid-canvas").append(document.querySelector("#analysis-controls").content.cloneNode(true));
  const analysisTabs = [...root.querySelectorAll("[data-analysis]")];
  const panel = $("#analysis-panel"), toggle = $("#analysis-toggle");
  function openResults(open) {
    panel.hidden = !open || toggle.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
  }

  function selectMode(mode) {
    const recording = current();
    if (state.recorder || askingForMic || recording?.busy) return;
    updateMode(mode);
    if (body.classList.contains("has-recorded") && recording?.audio && recording.source !== "text") {
      analyze(recording, mode);
    } else show();
  }

  function updateMode(mode) {
    state.analysis = mode;
    const url = new URL(location.href);
    if (mode === "auto") url.searchParams.delete("mode");
    else url.searchParams.set("mode", mode);
    history.replaceState(null, "", url);
  }
  for (const tab of analysisTabs) on(tab, "click", () => selectMode(tab.dataset.analysis));
  on(toggle, "click", () => openResults(panel.hidden));
  on($("#analysis-close"), "click", () => { openResults(false); toggle.focus(); });
  on(document, "keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden) { openResults(false); toggle.focus(); }
  });

  function showAnalysis(recording) {
    const mode = recording?.analysis ?? state.analysis;
    if (mode !== state.analysis && body.classList.contains("has-recorded") && !state.recorder) updateMode(mode);
    for (const tab of analysisTabs) {
      tab.disabled = Boolean(state.recorder || recording?.busy);
      tab.setAttribute("aria-pressed", String(tab.dataset.analysis === state.analysis));
    }
    const result = recording?.results[mode];
    toggle.hidden = !result || recording.busy;
    if (toggle.hidden) { openResults(false); return; }
    const label = analysisTabs.find(tab => tab.dataset.analysis === mode).textContent;
    toggle.textContent = "Kết quả";
    $("#analysis-title").textContent = mode === "auto" ? "Sự kiện âm thanh" : label;
    showResults($("#analysis-output"), mode, result, selectMode, recording.results.auto);
  }

  const mic = $("#mic-button"), wrapper = $("#voice-control-wrapper"), timer = $("#recording-timer");
  const card = $("#active-record-card"), addCard = $("#add-record-card"), editor = $("#transcript-editor");
  const playButton = $("#quick-play-btn"), readButton = $("#quick-tts-btn");
  const popovers = [];
  const draftLine = $("#draft-line"), draftInput = $("#draft-input"), restoreButton = $("#restore-btn");
  const cardAt = (index) => (state.recordings[index] ?? state.draft ? card : addCard);
  let sliding = null;

  // -- Bong bóng và giao diện sáng tối --

  const canvas = $(".bubble-canvas"), title = $(".title-display-font"), dock = $(".upload-dock");
  const homeButton = $("#back-home-btn"), menuButton = $("#feature-menu-btn");
  // Hai canvas bong bóng cùng phủ kín khung nên dùng chung gốc toạ độ.
  const rectangle = (element) => {
    const box = canvas.getBoundingClientRect(), { left, right, top, bottom } = element.getBoundingClientRect();
    return { left: left - box.left, right: right - box.left, top: top - box.top, bottom: bottom - box.top };
  };
  const circle = (element) => {
    const { left, right, top, bottom } = rectangle(element);
    return { x: (left + right) / 2, y: (top + bottom) / 2, radius: (right - left) / 2 };
  };
  // Bong bóng chức năng vỡ khi chạm thẻ hoặc chạm giắc đang kéo, còn chạm nút thì chỉ nảy ra.
  const menuObstacles = () => {
    const sharp = [...root.querySelectorAll(".floating-card"), card.hidden ? addCard : card]
      .map((element) => ({ ...rectangle(element), sharp: true, shy: MENU_SHY }));
    if (!addCard.hidden) sharp.push({ ...rectangle(draftLine), sharp: true, shy: MENU_SHY });
    if (cards.dragging) {
      const box = canvas.getBoundingClientRect();
      sharp.push({ x: cards.dragging[0] - box.left, y: cards.dragging[1] - box.top, radius: 12, sharp: true });
    }
    const soft = [title, $("#theme-toggle-btn"), $("#prev-record-btn"), $("#next-record-btn")].map(rectangle);
    return [...sharp, ...[...soft, circle(mic), rectangle(dock), circle(homeButton)].map((block) => ({ ...block, soft: true }))];
  };
  let bubbles, menu, cards;
  const isDark = setupTheme(root, { sweep: layout.sweep, still, bubbles: () => [bubbles, menu], signal });
  bubbles = new Bubbles($("#feature-bubbles-stage"), canvas, {
    ...layout.bubbles, obstacles: () => [rectangle(title), rectangle(dock), circle(mic)], isDark, still, signal });
  menu = new Bubbles($("#menu-stage"), $(".menu-canvas"), { ...layout.menu, obstacles: menuObstacles, isDark, still, signal });
  on($("#theme-toggle-btn"), "click", () => { bubbles.draw(); menu.draw(); });
  const guide = new Guide(root, { isDark, still, signal });

  // -- Thẻ nổi và dây --

  cards = new Cards(root, {
    size: layout.cards, connected: state.connected, signal,
    central: () => (card.hidden ? addCard : card), sliding: () => sliding !== null,
    onConnect: (key) => { if (key === "tts") updatePlayback(); },
  });
  const plugIn = (only) => Object.keys(state.connected).forEach((key) => cards.connect(key, key === only));

  for (const [key, id] of [["pitch", "#pitch"], ["speed", "#speed"]]) {
    const slider = $(`${id}-slider`), value = $(`${id}-val`);
    const show = () => { value.textContent = `${state[key].toFixed(2)}x`; };
    slider.value = state[key];
    show();
    on(slider, "input", () => {
      state[key] = Number(slider.value);
      show();
      if (state.connected.tts) updatePlayback();
      else cards.connect("tts", true);
    });
  }

  on($("#voice-btn"), "click", () => {
    const names = Object.keys(options.voices);
    if (!names.length) return;
    state.voice = names[(names.indexOf(state.voice) + 1) % names.length];
    showOptions();
    if (current()?.source === "text" && playing?.kind === "record" && !player.paused) busy(playButton, playRecording);
  });

  function showOptions() {
    const label = options.voices[state.voice];
    if (label) {
      $("#voice-name").textContent = label.split(/[(,]/)[0].trim();
      $("#voice-btn").dataset.tip = `${label}. Bấm để đổi giọng đọc.`;
    }
    const wer = $("#asr-wer");
    if (wer && options.wer) {
      wer.textContent = `WER ${(options.wer * 100).toLocaleString("vi", { maximumFractionDigits: 1 })}%`;
      wer.dataset.tip = "Tỷ lệ từ sai của Zipformer trên bản ghi giọng thật (results/tts.json)";
    }
    editor.maxLength = draftInput.maxLength = options.max_characters;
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

  function badge({ source, name: file, sound, busy: working, failed, analysis, results }) {
    if (source === "text") return file;
    if (sound) return sound.speech ? `${layout.speechBadge} · ${sound.shares.voice}%` : soundName(sound);
    if (working) return "Đang nhận dạng…";
    if (!failed && analysis === "bird") return results.bird.detected[0]?.label ?? "Chưa rõ loài chim";
    if (!failed && analysis === "respiratory") return "Âm thanh hô hấp";
    return failed ? "Chưa xử lý được" : file;
  }

  function placeholder({ source, original, sound, busy: working, failed }) {
    if (original) return original;
    if (sound && !sound.speech) return "Nhập văn bản để tạo giọng đọc…";
    if (source === "text") return "Nhập câu cần đọc…";
    if (failed) return "Chưa nhận dạng được bản ghi này";
    return working ? "Đang nghe bản ghi…" : "Không nghe ra câu nào";
  }

  function show() {
    const recording = current();
    body.classList.toggle("has-recordings", state.recordings.length > 0 || Boolean(state.draft));
    card.hidden = !recording;
    card.classList.toggle("is-draft", recording !== null && recording === state.draft);
    addCard.hidden = Boolean(recording);
    showAnalysis(recording);
    showCards(recording);
    showList();
    if (!recording) return;
    const listening = state.recorder?.recording === recording;
    if (recording !== state.draft) $("#summary-badge-text").textContent = listening ? "Đang ghi âm…" : badge(recording);
    $("#summary-duration").textContent = clock(Math.round(recording.duration));
    $("#record-counter").textContent = `${state.index + 1} / ${state.recordings.length}`;
    showTranscript(recording);
    editor.placeholder = listening && state.analysis === "auto" ? "Hãy nói, chữ sẽ hiện ở đây…"
      : recording.analysis && recording.analysis !== "auto" && !recording.busy && !recording.failed
        ? "Nhập văn bản để tạo giọng đọc…" : placeholder(recording);
    restoreButton.hidden = Boolean(recording.transcript) || !recording.original;
    showSound(recording);
    const [low, high] = layout.barHeights;
    bars.forEach((bar, i) => { bar.style.height = `${low + (high - low) * (recording.levels?.[i] ?? 0)}px`; });
    showProgress();
    showPlayer();
  }

  function showTranscript(recording) {
    const previewing = recording.preview !== undefined;
    card.classList.toggle("is-transcribing", previewing);
    editor.readOnly = previewing;
    const text = recording.preview ?? recording.transcript;
    if (editor.value !== text) {
      editor.value = text;
      if (previewing) editor.scrollTop = editor.scrollHeight;
    }
  }

  /** Không có lời nói thì ô văn bản hiện hình của tiếng động. Bấm vào ô vẫn gõ chữ được. */
  function showSound(recording) {
    const sound = soundOnly(recording), panel = $("#sound-view");
    panel.hidden = !sound || Boolean(recording.preview ?? recording.transcript);
    $("#transcript-view").classList.toggle("has-sound", !panel.hidden);
    if (panel.hidden) return;
    const image = $("#sound-picture");
    image.hidden = !sound.key;
    if (sound.key && image.getAttribute("src") !== picture(sound.key)) image.src = picture(sound.key);
    $("#sound-name").textContent = soundName(sound);
    $("#sound-note").textContent = sound.sure ? "Bản ghi này không có lời nói" : `Cũng giống: ${sound.candidates.slice(1).join(", ")}`;
  }

  function showCards(recording) {
    const heard = recording?.recognized, sound = recording?.sound;
    const asr = $("#asr-result");
    asr.textContent = heard
      ? `Khẩu lệnh: ${heard.command ? `“${heard.command}”` : "không khớp"}. HMM nghe: “${heard.hmm || "không rõ"}”.`
      : recording && soundOnly(recording) ? "Bản ghi này không có lời nói để nhận dạng." : asrIntro;
    asr.dataset.tip = heard ? asr.textContent : "";
    soundTitle.textContent = !sound ? soundIntro : sound.speech ? "Tiếng người nói" : soundName(sound);
    const icon = $("#sound-icon"), key = sound && !sound.speech && sound.key;
    icon.hidden = !key;
    if (key) icon.src = picture(key);
    soundTitle.hidden = !soundTitle.textContent.trim();
    soundTitle.dataset.tip = sound && !sound.speech ? `Gần nhất: ${sound.candidates.join(", ")}` : "";
    const result = recording?.results[recording.analysis];
    const scores = new Map();
    if (recording?.analysis === "auto" && result) {
      for (const event of result.events) {
        scores.set(event.label, Math.max(scores.get(event.label) ?? 0, event.score));
      }
      soundTitle.textContent = "Độ tin cậy từng âm";
      soundTitle.hidden = false;
    } else if (recording?.analysis === "bird" && result) {
      for (const bird of result.detected) scores.set(bird.label, bird.score);
    }
    const ranked = [...scores].sort((a, b) => b[1] - a[1]);
    $("#name-voice").textContent = "Giọng nói";
    for (const [i, part] of ["voice", "noise", "animal"].entries()) {
      if (!$(`#stat-${part}`)) continue;  // bản điện thoại không có dòng động vật
      if (recording?.analysis === "auto" || recording?.analysis === "bird") {
        const [label, score] = ranked[i] ?? ["", 0];
        $("#name-" + part).textContent = label;
        $("#stat-" + part).textContent = label ? Math.round(score * 100) + "%" : "–";
        $("#bar-" + part).style.width = score * 100 + "%";
        continue;
      }
      const share = sound?.shares[part];
      $(`#stat-${part}`).textContent = share === undefined ? "–" : `${share}%`;
      $(`#bar-${part}`).style.width = `${share ?? 0}%`;
      const group = { noise: "nhiễu", animal: "động vật" }[part];
      if (!group) continue;
      const found = share >= NAMED_SHARE ? sound.best[group].label : null;
      $(`#name-${part}`).textContent = { noise: "Nhiễu nền", animal: "Động vật" }[part] + (found ? ` · ${found}` : "");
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
    $("#sound-view").classList.toggle("is-playing", !player.paused && playing?.recording === current());
    const active = !player.paused && playing?.recording === current() ? playing?.kind : null;
    $("#quick-play-icon").textContent = active === "record" ? "pause" : "play_arrow";
    readButton.firstElementChild.textContent = active === "speech" ? "pause" : "volume_up";
    const label = active === "record" ? "Tạm dừng" : current() === state.draft ? "Tạo giọng đọc và nghe" : "Nghe lại";
    playButton.setAttribute("aria-label", label);
    playButton.dataset.tip = label;
  }

  function seek(progress) {
    const recording = current();
    recording.progress = Math.max(0, Math.min(1, progress));
    if (playing?.kind === "record" && playing.recording === recording && Number.isFinite(player.duration)) {
      player.currentTime = recording.progress * player.duration;
    }
    showProgress();
  }

  let emptied;
  on(editor, "input", () => {
    const recording = current();
    if (!recording) return;
    recording.transcript = editor.value;
    recording.userEdited = true;
    restoreButton.hidden = Boolean(recording.transcript) || !recording.original;
    showSound(recording);
    clearTimeout(emptied);
    if (recording === state.draft && !editor.value) {
      emptied = setTimeout(() => { if (current() === state.draft && !editor.value) dropDraft(); }, EMPTY_MS);
    }
  });

  function restore() {
    const recording = current();
    recording.transcript = recording.original;
    show();
    editor.focus({ preventScroll: true });
    editor.setSelectionRange(editor.value.length, editor.value.length);
  }
  on(restoreButton, "click", restore);
  on(editor, "keydown", (event) => {
    if (event.key !== "Tab" || event.shiftKey || restoreButton.hidden) return;
    event.preventDefault();
    restore();
  });

  /** Đọc chữ trong ô thành một bản ghi mới. Bản ghi cũ, nếu có, lấy lại nội dung gốc của nó. */
  async function createSpoken(from) {
    const text = from.transcript.trim(), spoken = makeRecording({ source: "text", transcript: text, original: text });
    if (!text) throw new Error("Hãy nhập câu cần đọc.");
    await audioOf(spoken);
    if (current() !== from) return;  // đã sang chỗ khác hoặc xoá bản nháp trong lúc chờ
    if (from === state.draft) {
      spoken.transcript = from.transcript;  // có thể vừa gõ thêm
      state.draft = null;
      addRecording(spoken);
      show();
    } else {
      from.transcript = from.original;
      addRecording(spoken);
      state.index = state.recordings.indexOf(from);
      showList();
      await slideTo(0);
    }
    await playRecording();
  }

  on(playButton, "click", async () => {
    if (!player.paused && playing?.kind === "record") { player.pause(); return; }
    if (playButton.getAttribute("aria-busy") === "true") return;
    const recording = current();
    let create = recording === state.draft;
    if (!create && edited(recording)) {
      const answer = await guide.speak(playButton, {
        say: ["Tạo bản ghi mới chứ?", "Chữ trong ô đã khác bản gốc. Máy sẽ đọc phần chữ mới thành một bản ghi riêng."],
        choices: [["create", "Tạo bản ghi mới"], ["original", "Nghe bản gốc"]],
      });
      if (!answer || signal.aborted) return;
      create = answer === "create";
    }
    busy(playButton, create ? () => createSpoken(recording) : playRecording);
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

  // -- Dòng nhập văn bản: gõ chữ thì nảy ra thành thẻ, xoá hết thì thu về --

  let settle = null;  // dừng chuyển động đang dở

  /** Kính chảy từ khung `from` sang khung `to` rồi nhún về chỗ; `leaving` mờ đi, `arriving` hiện ra. */
  function morph(from, to, leaving, arriving, text) {
    settle?.();
    if (still) return;
    const glass = document.createElement("div"), stage = $(".liquid-canvas");
    glass.className = "morph morph-text liquid-glass-card";
    glass.textContent = text;
    stage.append(glass, leaving);
    const opening = to.height > from.height, frames = [];
    // Lò xo tắt dần. Bề ngang đi trước, chiều cao theo sau nên khung như rơi xuống rồi giãn ra.
    const spring = (t) => (t <= 0 ? 0 : 1 - Math.exp(-6 * t) * Math.cos(10.5 * t));
    for (let i = 0; i <= 45; i++) {
      const t = i / 45 * 1.15, across = spring(t), down = spring(t - (opening ? 0.12 : 0));
      const hop = Math.sin(Math.min(1, t / 0.24) * Math.PI) * -12;  // nhún lên trước khi đi
      const at = (key, share) => from[key] + (to[key] - from[key]) * share;
      const height = Math.max(24, at("height", down));
      frames.push({ left: `${at("left", across)}px`, top: `${at("top", down) + hop}px`, width: `${at("width", across)}px`,
                    height: `${height}px`, borderRadius: `${Math.min(24, height / 2)}px`,
                    opacity: t < 0.62 ? 1 : Math.max(0, 1 - (t - 0.62) / 0.3) });
    }
    const animations = [
      glass.animate(frames, { duration: 900, fill: "forwards" }),
      leaving.animate([{ opacity: 1 }, { opacity: 0, transform: "scale(0.94)" }], { duration: 240, easing: "ease-out", fill: "forwards" }),
      ...arriving.map((element) => element.animate([{ opacity: 0 }, { opacity: 0, offset: 0.42 }, { opacity: 1 }], { duration: 760 })),
    ];
    settle = () => {
      settle = null;
      animations.forEach((animation) => animation.cancel());
      glass.remove();
      leaving.remove();
    };
    animations[0].finished.then(() => settle?.()).catch(() => {});
  }

  /** Bản sao đứng yên của thẻ sắp ẩn, để nó mờ dần thay vì biến mất ngay. */
  function ghost(element) {
    const copy = element.cloneNode(true), { left, top, width, height } = element.getBoundingClientRect();
    copy.querySelector("#draft-line")?.remove();
    copy.inert = true;
    copy.classList.add("morph");
    Object.assign(copy.style, { left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px`, maxWidth: "none" });
    return copy;
  }

  function startDraft() {
    const text = draftInput.value, from = draftLine.getBoundingClientRect(), leaving = ghost(addCard);
    state.draft = makeRecording({ source: "text", transcript: text });
    setMode("text");
    show();
    draftInput.value = "";
    morph(from, card.getBoundingClientRect(), leaving, [card], text);
    editor.focus({ preventScroll: true });
    editor.setSelectionRange(text.length, text.length);
  }

  function dropDraft() {
    const from = card.getBoundingClientRect(), leaving = ghost(card), typing = document.activeElement === editor;
    state.draft = null;
    show();
    morph(from, draftLine.getBoundingClientRect(), leaving, [addCard], "");
    if (typing) draftInput.focus({ preventScroll: true });
  }

  on(draftInput, "input", (event) => { if (draftInput.value && !event.isComposing) startDraft(); });
  on(draftInput, "compositionend", () => { if (draftInput.value) startDraft(); });

  on($("#prev-record-btn"), "click", () => slideTo(Math.max(-1, state.index - 1)));
  on($("#next-record-btn"), "click", () => slideTo(Math.min(state.recordings.length, state.index + 1)));
  on($("#big-plus-btn"), "click", () => mic.click());

  // -- Các bảng nổi --

  function popover(button, panel, { open, close } = {}) {
    const set = (shown) => {
      if (!shown && panel.classList.contains("is-open")) close?.();
      panel.classList.toggle("is-open", shown);
      panel.setAttribute("aria-hidden", String(!shown));
      button.setAttribute("aria-expanded", String(shown));
    };
    popovers.push(() => set(false));
    on(button, "click", (event) => {
      event.stopPropagation();
      const shown = !panel.classList.contains("is-open");
      closePopovers();
      if (shown) open?.(event);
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
  const tabs = [...root.querySelectorAll(".record-tab")];
  function showList() {
    const shown = state.recordings.filter((recording) => kindOf(recording) === state.listKind);
    for (const tab of tabs) {
      const count = state.recordings.filter((recording) => kindOf(recording) === tab.dataset.kind).length;
      tab.querySelector("span").textContent = `· ${count}`;
      tab.setAttribute("aria-selected", String(tab.dataset.kind === state.listKind));
    }
    rows.replaceChildren(...shown.map((recording) => {
      const row = document.querySelector("template#record-row").content.firstElementChild.cloneNode(true);
      row.classList.toggle("is-active", recording === current());
      row.querySelector("[data-icon]").textContent = { mic: "mic", upload: "upload_file", text: "record_voice_over" }[recording.source];
      const key = soundOnly(recording)?.key, image = row.querySelector("[data-picture]");
      image.hidden = !key;
      row.querySelector("[data-icon]").hidden = Boolean(key);
      if (key) image.src = picture(key);
      row.querySelector("[data-name]").textContent = recording.name;
      row.querySelector("[data-time]").textContent = clock(recording.createdAt.getHours() * 60 + recording.createdAt.getMinutes());
      row.addEventListener("click", () => slideTo(state.recordings.indexOf(recording)));
      return row;
    }));
    if (shown.length) return;
    const empty = document.createElement("p");
    empty.className = "record-list-empty";
    empty.textContent = state.listKind === "spoken" ? "Chưa có giọng nào được tạo từ văn bản." : "Chưa có bản ghi âm nào.";
    rows.append(empty);
  }
  for (const tab of tabs) on(tab, "click", () => { state.listKind = tab.dataset.kind; showList(); });
  popover($("#record-list-btn"), list, { open: () => {
    if (current()) state.listKind = kindOf(current());
    showList();
    placeList();
  } });
  on($("#record-list-close"), "click", closePopovers);
  on(window, "resize", placeList);

  const features = $("#feature-popover");
  const [menuBubble] = menu.bubbles;
  popover(menuButton, features, {
    // Bong bóng nổ ở chỗ bấm và danh sách bung ra từ đó.
    open: (event) => {
      const box = menuButton.getBoundingClientRect(), middle = [box.left + box.width / 2, box.top + box.height / 2];
      const [x, y] = event.detail ? [event.clientX, event.clientY] : middle;  // detail = 0: bấm bằng bàn phím
      const { offsetWidth: width, offsetHeight: height } = features;
      const left = Math.max(12, Math.min(innerWidth - width - 12, middle[0] - width / 2));
      const top = Math.max(12, Math.min(innerHeight - height - 12, middle[1] - 28));
      features.style.left = `${left}px`;
      features.style.top = `${top}px`;
      features.style.setProperty("--from-x", `${middle[0] - left}px`);
      features.style.setProperty("--from-y", `${middle[1] - top}px`);
      menu.pop(menuBubble, x - middle[0], y - middle[1]);
      if (!event.detail) setTimeout(() => features.querySelector("a").focus(), 60);
    },
    close: () => {
      if (still) menu.scatter();
      else { menuBubble.respawnIn = MENU_BACK_SECONDS; menu.start(); }
    },
  });
  for (const link of features.querySelectorAll("a")) {
    on(link, "click", (event) => {
      event.preventDefault();
      const key = link.hash.replace("#detail-", "");
      cards.connect(key, true);
      closePopovers();
      guide.explainCard(key);
    });
  }
  on($("#guide-btn"), "click", () => { closePopovers(); guide.reset(); guide.tour(); });

  popover($("#share-record-btn"), $("#record-share-popover"));
  const words = () => {
    const text = current().transcript || current().original;
    if (!text) throw new Error("Bản ghi này không có chữ.");
    return text;
  };
  const share = {
    link: async () => { await navigator.clipboard.writeText(location.href); return "Đã sao chép liên kết"; },
    copy: async () => { await navigator.clipboard.writeText(words()); return "Đã sao chép nội dung"; },
    audio: async () => { save(await downloadAudio(current()), `${fileName(current())}.wav`); return "Đã tải tệp .wav"; },
    text: async () => {
      save(new Blob([words()], { type: "text/plain;charset=utf-8" }), `${fileName(current())}.txt`);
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

  /** Mở trang bản ghi, thả bong bóng chức năng, và hướng dẫn nếu là lần đầu. */
  async function openRecordings() {
    const here = body.classList.contains("has-recorded");
    body.classList.add("has-recorded");
    show();
    if (here) return;
    await pause(still ? 0 : ARRIVE_MS);
    if (signal.aborted || state.recorder || !body.classList.contains("has-recorded")) return;
    menu.scatter();
    await guide.tour();
  }

  async function newText() {
    if (!state.draft && state.recordings.length) state.index = -1;
    setMode("text");
    await openRecordings();
    (state.draft ? editor : draftInput).focus({ preventScroll: true });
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

  for (const bubble of root.querySelectorAll("#feature-bubbles-stage .liquid-bubble")) {
    on(bubble, "click", (event) => leaveHome(() => {
      plugIn(bubble.dataset.targetCard);
      if ("newText" in bubble.dataset) newText();
      else openRecordings();
    }, bubble, event));
  }
  on($("#open-records-btn"), "click", () => leaveHome(openRecordings));

  on(homeButton, "click", () => {
    closePopovers();
    openResults(false);
    menu.stop();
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
    setMode("text");
    const tick = () => {
      const { recording, startedAt } = state.recorder;
      const seconds = (performance.now() - startedAt) / 1000;
      recording.duration = Math.floor(seconds);
      $("#summary-duration").textContent = timer.textContent = clock(seconds);
      if (seconds >= options.record_seconds) stopRecording();
    };
    ticking = setInterval(tick, 200);
    tick();
  }

  async function startRecording() {
    closePopovers();
    stopPlaying();
    if (!navigator.mediaDevices) { notify("Trình duyệt chỉ cho dùng micro ở localhost hoặc https."); return; }
    const recording = makeRecording({ source: "mic", preview: "" });
    function onText(text) {
      if (!text || recording.userEdited) return;
      const value = capital(text);
      if (recording.preview === undefined) {
        recording.original = recording.transcript = value;
      } else {
        recording.preview = value;
      }
      if (current() === recording) view.showTranscript(recording);
    }
    let capture;
    try {
      capture = await record({ clean: false, onText: state.analysis === "auto" ? onText : null });
    } catch {
      notify("Không dùng được micro. Hãy cấp quyền micro cho trang, hoặc tải tệp lên.");
      return;
    }
    sliding?.cancel();
    sliding = null;
    addRecording(recording);
    state.recorder = { ...capture, recording, startedAt: performance.now() };
    if (!body.classList.contains("has-recorded")) bubbles.popAll();
    view.showRecording();
    view.show();
  }

  async function stopRecording() {
    const { stop, recording } = state.recorder;
    state.recorder = null;
    const { final, blob } = stop();
    recording.busy = true;
    if (recording.preview) {
      recording.original = recording.transcript = recording.preview;
      delete recording.preview;
    }
    const waveform = setAudio(recording, blob);
    view.showRecording();
    view.openRecordings();
    const text = await final;
    if (text) {
      recording.original = capital(text);
      if (!recording.userEdited) recording.transcript = recording.original;
      delete recording.preview;
      view.show();
    }
    await waveform;
    await analyze(recording, state.analysis);
  }

  on(mic, "click", async () => {
    if (askingForMic) return;
    if (state.recorder) { stopRecording(); return; }
    askingForMic = true;
    try { await startRecording(); }
    finally { askingForMic = false; }
  });

  const recordingLocked = () => Boolean(state.recorder) || askingForMic;

  function openFile(file) {
    if (!file) return;
    if (recordingLocked()) { notify("Hãy dừng ghi âm trước khi tải tệp."); return; }
    closePopovers();
    stopPlaying();
    sliding?.cancel();
    sliding = null;
    if (!body.classList.contains("has-recorded")) bubbles.popAll();
    processAudio(addRecording(makeRecording({ source: "upload", name: file.name })), file);
    openRecordings();
  }

  const input = $("#audio-file-input");
  on($("#upload-audio-btn"), "click", () => input.click());
  on(input, "change", () => {
    const [file] = input.files;
    input.value = "";
    openFile(file);
  });

  const dropHint = document.querySelector("#file-drop-hint");
  const isFileDrag = (event) => event.dataTransfer?.types.includes("Files");
  let dragDepth = 0;
  function clearFileDrag() {
    dragDepth = 0;
    dropHint.hidden = true;
  }

  on(window, "dragenter", (event) => {
    if (!isFileDrag(event)) return;
    event.preventDefault();
    dragDepth++;
    dropHint.hidden = recordingLocked();
  });
  on(window, "dragover", (event) => {
    if (!isFileDrag(event)) return;
    event.preventDefault();
    dropHint.hidden = recordingLocked();
    event.dataTransfer.dropEffect = dropHint.hidden ? "none" : "copy";
  });
  on(window, "dragleave", (event) => {
    if (!isFileDrag(event)) return;
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dropHint.hidden = true;
  });
  on(window, "drop", (event) => {
    if (!isFileDrag(event)) return;
    event.preventDefault();
    clearFileDrag();
    const files = event.dataTransfer.files;
    if (files.length > 1) { notify("Hãy thả từng tệp âm thanh một."); return; }
    openFile(files[0]);
  });
  on(window, "blur", clearFileDrag);

  signal.addEventListener("abort", () => {
    clearFileDrag();
    clearInterval(ticking);
    clearTimeout(emptied);
    settle?.();
    stopPlaying();
  });
  view = { show, openResults, showTranscript, showPlayer, showProgress, showOptions, showRecording, openRecordings, unmount: () => controller.abort() };
  setMode(state.mode);
  showOptions();
  show();
  showRecording();
  if (body.classList.contains("has-recorded")) menu.scatter();
  else if (!state.recorder) bubbles.inflate();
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

setupTooltip(document.querySelector("#tooltip"));
const mountForWidth = () => { view?.unmount(); mount(wide.matches ? "desktop" : "phone"); };
wide.addEventListener("change", mountForWidth);
mountForWidth();

request("/api/options").then((response) => response.json()).then((loaded) => {
  Object.assign(options, loaded);
  [state.voice] = Object.keys(options.voices);
  view.showOptions();
}).catch((error) => notify(error.message));
