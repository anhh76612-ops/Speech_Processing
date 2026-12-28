// Đổi giao diện sáng tối. Bản máy tính có hiệu ứng loang màu quét ngang như trong thiết kế.

const KEY = "aether-voice-theme";
const SWEEP_MS = 1850;
const SVG = "http://www.w3.org/2000/svg";

const cubic = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);
const sine = (t) => -(Math.cos(Math.PI * t) - 1) / 2;
const clamp = (x, low, high) => Math.max(low, Math.min(high, x));

function svg(name, attributes, parent) {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  parent?.append(element);
  return element;
}

function load() {
  try { return localStorage.getItem(KEY) === "dark"; } catch { return false; }
}

function save(dark) {
  try { localStorage.setItem(KEY, dark ? "dark" : "light"); } catch { /* chế độ riêng tư */ }
}

/**
 * Gắn nút đổi giao diện. `sweep` chọn hiệu ứng quét; `bubbles()` trả về các nhóm bong bóng, theo thứ tự canvas trong trang.
 * Trả về hàm hỏi xem đang tối hay không.
 */
export function setupTheme(root, { sweep, still, bubbles, signal }) {
  const button = root.querySelector("#theme-toggle-btn"), icon = root.querySelector("#theme-toggle-icon");
  const label = root.querySelector("#theme-toggle-label"), canvas = root.querySelector(".liquid-canvas");
  const notice = document.querySelector("#notice");
  // Bản điện thoại đặt lớp trên body, bản máy tính đặt trên khung để chụp lại được cả hai nền.
  const host = sweep ? canvas : document.body;
  let dark = load(), thumb = 0, frame = null, layers = [];

  const slide = (p) => {
    thumb = p;
    button.style.setProperty("--thumb-p", p.toFixed(4));
    icon.textContent = p >= 0.5 ? "dark_mode" : "light_mode";
  };

  function apply() {
    host.classList.toggle("theme-dark", dark);
    notice.classList.toggle("theme-dark", dark);
    button.setAttribute("aria-pressed", String(dark));
    button.setAttribute("aria-label", dark ? "Chuyển sang giao diện sáng" : "Chuyển sang giao diện tối");
    if (!sweep) {
      icon.textContent = dark ? "light_mode" : "dark_mode";
      label.textContent = dark ? "Sáng" : "Tối";
    }
  }

  function clear() {
    cancelAnimationFrame(frame);
    canvas.classList.remove("theme-transitioning");
    layers.forEach((layer) => layer.remove());
    layers = [];
  }

  /** Bản chụp của giao diện cũ, phủ lên trên rồi bị xoá dần. */
  function snapshot() {
    const overlay = document.createElement("div"), box = canvas.getBoundingClientRect();
    overlay.className = "theme-sweep-overlay";
    overlay.classList.toggle("theme-dark", host.classList.contains("theme-dark"));
    overlay.setAttribute("aria-hidden", "true");
    overlay.inert = true;
    const clone = canvas.cloneNode(true);
    Object.assign(clone.style, { position: "fixed", left: `${box.left}px`, top: `${box.top}px`,
                                 width: `${box.width}px`, height: `${box.height}px`, margin: "0" });
    // Giữ nguyên chỗ của những phần đang chuyển động.
    const moving = ".floating-card, .liquid-bubble, .ripple-ring, .wave-bar";
    const copies = clone.querySelectorAll(moving);
    canvas.querySelectorAll(moving).forEach((element, i) => {
      copies[i].style.transform = getComputedStyle(element).transform;
    });
    clone.querySelector("#theme-toggle-btn").style.visibility = "hidden";
    for (const id of ["transcript-editor", "draft-input", "pitch-slider", "speed-slider"]) {
      const real = canvas.querySelector(`#${id}`), copy = clone.querySelector(`#${id}`);
      copy.value = real.value;
      copy.scrollTop = real.scrollTop;
    }
    // Nội dung canvas không đi theo cloneNode.
    const drawn = clone.querySelectorAll(".bubble-canvas");
    bubbles().forEach((group, i) => drawn[i].replaceWith(group.snapshot()));
    overlay.append(clone);
    return overlay;
  }

  /** Mặt nạ mép loang: sáu thuỳ elip bị nhiễu và làm mờ, kéo theo một tấm che phía sau. */
  function mask(width, height) {
    const id = `sweep-${Math.random().toString(36).slice(2)}`;
    const image = svg("svg", { width: 0, height: 0, "aria-hidden": "true", style: "position:fixed;pointer-events:none" });
    const defs = svg("defs", {}, image);
    const filter = svg("filter", { id: `${id}-filter`, x: "-35%", y: "-35%", width: "170%", height: "170%" }, defs);
    svg("feTurbulence", { type: "fractalNoise", baseFrequency: "0.0065 0.0095", numOctaves: 3,
                          seed: dark ? 14 : 29, result: "noise" }, filter);
    svg("feDisplacementMap", { in: "SourceGraphic", in2: "noise", scale: 155, xChannelSelector: "R",
                               yChannelSelector: "G", result: "displaced" }, filter);
    svg("feGaussianBlur", { in: "displaced", stdDeviation: 88 }, filter);
    const area = svg("mask", { id, maskUnits: "userSpaceOnUse", x: 0, y: 0, width, height }, defs);
    svg("rect", { x: 0, y: 0, width, height, fill: "white" }, area);
    const group = svg("g", { filter: `url(#${id}-filter)` }, area);
    const lobes = [[0.06, 0.25, 0.02, 1.08], [0.24, 0.23, 0.09, 0.96], [0.44, 0.27, 0.00, 1.14],
                   [0.65, 0.24, 0.07, 1.02], [0.84, 0.26, 0.03, 1.10], [0.98, 0.23, 0.11, 0.95]]
      .map(([y, ry, lag, lead]) => ({ lag, lead, element: svg("ellipse", {
        cx: dark ? -480 : width + 480, cy: Math.round(height * y), rx: 120, ry: Math.round(height * ry),
        fill: "black" }, group) }));
    const trail = svg("rect", { x: dark ? -540 : width + 540, y: -280, width: 0, height: height + 560,
                                fill: "black" }, group);
    return { image, url: `url(#${id})`, lobes, trail };
  }

  function run() {
    clear();
    const width = innerWidth, height = innerHeight, toDark = dark;
    const overlay = snapshot(), { image, url, lobes, trail } = mask(width, height);
    const aura = document.createElement("div");
    aura.className = "theme-encroach-aura";
    aura.setAttribute("aria-hidden", "true");
    aura.style.background = toDark
      ? "linear-gradient(90deg, rgba(42, 44, 68, 0) 0%, rgba(42, 44, 68, 0.46) 35%, rgba(56, 46, 78, 0.60) 50%, rgba(30, 26, 50, 0.46) 65%, rgba(30, 26, 50, 0) 100%)"
      : "linear-gradient(90deg, rgba(42, 44, 68, 0) 0%, rgba(36, 40, 64, 0.44) 35%, rgba(58, 52, 82, 0.56) 50%, rgba(54, 66, 94, 0.44) 65%, rgba(54, 66, 94, 0) 100%)";
    overlay.style.webkitMaskImage = overlay.style.maskImage = url;
    layers = [overlay, image, aura];
    document.body.append(...layers);
    canvas.classList.add("theme-transitioning");
    apply();

    const from = thumb, to = toDark ? 1 : 0, started = performance.now();
    const step = (now) => {
      const raw = clamp((now - started) / SWEEP_MS, 0, 1), eased = sine(raw);
      slide(from + (to - from) * cubic(Math.min(1, raw / 0.58)));
      for (const { lag, lead, element } of lobes) {
        const reach = Math.min(1.18, sine(clamp((eased - lag) / 0.89, 0, 1)) * lead);
        element.setAttribute("rx", (140 + reach * width * 0.52).toFixed(1));
        element.setAttribute("cx", (toDark ? reach * (width + 680) - 460
                                           : width + 460 - reach * (width + 680)).toFixed(1));
      }
      const covered = Math.max(0, eased * (width + 1080) - 360);
      trail.setAttribute("x", (toDark ? -540 : width + 540 - covered).toFixed(1));
      trail.setAttribute("width", (covered + 540).toFixed(1));
      aura.style.opacity = Math.sin(raw * Math.PI).toFixed(3);
      aura.style.transform = `translateX(${((toDark ? 1 : -1) * (eased * 92 - 46)).toFixed(2)}%)`;
      if (raw < 1) frame = requestAnimationFrame(step);
      else clear();
    };
    frame = requestAnimationFrame(step);
  }

  button.addEventListener("click", () => {
    dark = !dark;
    save(dark);
    if (sweep && !still) run();
    else { apply(); if (sweep) slide(dark ? 1 : 0); }
  });
  signal.addEventListener("abort", () => { clear(); document.body.classList.remove("theme-dark"); });
  apply();
  if (sweep) slide(dark ? 1 : 0);
  return () => dark;
}
