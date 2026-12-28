// Hướng dẫn: bong bóng chat có đuôi chỉ vào thẻ hoặc nút, và bong bóng suy nghĩ nhắc nút lâu chưa dùng.
import { CARDS, HINTS, HOME, PLUG } from "./texts.js";

const SEEN = "xltn-huong-dan", USED = "xltn-nut-da-dung";
const HINT_FIRST_MS = 25_000, HINT_EVERY_MS = 40_000;  // nhịp nhắc nút chưa dùng
const HINT_STAYS_MS = 5000;
const UNUSED_MS = 3 * 24 * 3600 * 1000;               // lâu hơn thế này không dùng thì nhắc lại
const QUIET_MS = 4000;                                // chỉ nhắc khi người dùng đang ngơi tay
const TYPING_MS = 12_000;                             // đang đặt con trỏ trong ô chữ thì chờ lâu hơn
const TAIL = 30;                                      // độ dài đuôi bong bóng chat

const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
const mix = (a, b, t) => a + (b - a) * t;

function read(key) {
  try { return JSON.parse(localStorage.getItem(key)) ?? {}; } catch { return {}; }
}
function write(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* chế độ riêng tư */ }
}
function make(name, className, parent) {
  const element = document.createElement(name);
  element.className = className;
  parent?.append(element);
  return element;
}
const visible = (element) => {
  const box = element?.getBoundingClientRect();
  return Boolean(box?.width) && element.checkVisibility({ opacityProperty: true, visibilityProperty: true })
    && box.right > 0 && box.bottom > 0 && box.left < innerWidth && box.top < innerHeight;
};

/** `isDark()` chọn màu bong bóng. Mỗi bản giao diện (máy tính, điện thoại) có một Guide riêng. */
export class Guide {
  constructor(root, { isDark, still, signal }) {
    Object.assign(this, { root, isDark, still, signal, seen: read(SEEN), used: read(USED) });
    this.hinted = new Set();
    this.touched = performance.now();
    this.open = null;     // bong bóng chat đang hiện
    this.thought = null;  // bong bóng suy nghĩ đang hiện
    const touch = () => { this.touched = performance.now(); };
    for (const type of ["pointerdown", "keydown", "wheel"]) document.addEventListener(type, touch, { signal, capture: true });
    root.addEventListener("click", (event) => {
      const key = Object.keys(HINTS).find((selector) => event.target.closest(selector));
      if (!key) return;
      this.used[key] = Date.now();
      write(USED, this.used);
    }, { signal, capture: true });
    // Kéo thẻ cũng sinh ra click, nên chỉ cần nghe click là đủ cho cả bấm lẫn kéo.
    for (const card of root.querySelectorAll(".floating-card")) {
      card.addEventListener("click", (event) => {
        if (!event.target.closest(".card-plugin-btn")) this.explainCard(card.dataset.wire);
      }, { signal });
    }
    this.schedule(HINT_FIRST_MS);
    signal.addEventListener("abort", () => { clearTimeout(this.timer); this.open?.(null); this.thought?.(); });
  }

  first(key) {
    if (this.seen[key]) return false;
    this.seen[key] = true;
    write(SEEN, this.seen);
    return true;
  }

  /** Quên những gì đã giải thích, để xem lại từ đầu. */
  reset() {
    this.seen = {}; this.used = {};
    this.hinted.clear();
    write(SEEN, this.seen); write(USED, this.used);
  }

  card(key) { return this.root.querySelector(`.floating-card[data-wire="${key}"]`); }

  async explainCard(key) {
    const card = this.card(key);
    if (this.open || !visible(card) || !this.first(`card-${key}`)) return;
    await this.speak(card, { say: CARDS[key], spotlight: card });
  }

  /** Lần đầu mở trang bản ghi: cách cắm giắc, rồi nút Home. */
  async tour() {
    if (this.open) return;
    const cards = [...this.root.querySelectorAll(".floating-card")].filter(visible);
    const card = cards.find((item) => item.querySelector('.card-plugin-btn[aria-pressed="false"]')) ?? cards[0];
    if (card && this.first("plug")) {
      await this.speak(card.querySelector(".card-plugin-btn"), { say: PLUG, spotlight: card });
    }
    const home = this.root.querySelector("#back-home-btn");
    if (!this.signal.aborted && visible(home) && this.first("home")) await this.speak(home, { say: HOME, lift: home, round: true });
  }

  /**
   * Bong bóng chat chỉ vào `target`. `spotlight`: thẻ được giữ sáng, xung quanh tối lại. `lift`: nút được nâng lên.
   * `choices`: các nút trả lời [giá trị, nhãn]. Trả về giá trị được chọn, hoặc null khi bấm ra ngoài.
   */
  speak(target, { say: [title, text], spotlight, lift, round = false, choices = [["ok", "Đã hiểu"]] }) {
    this.open?.(null);
    this.thought?.();
    const layer = make("div", "guide-layer", document.body);
    layer.classList.toggle("theme-dark", this.isDark());
    const hole = spotlight && make("div", "guide-hole", layer);
    const chat = make("div", `chat${round ? " is-round" : ""}`, layer);
    chat.setAttribute("role", "dialog");
    chat.setAttribute("aria-label", title);
    chat.innerHTML = `<svg class="chat-tail" viewBox="0 0 40 ${TAIL + 12}" aria-hidden="true"><path d="M4 0 C 9 14, 5 28, 19 ${TAIL + 10} C 21 ${TAIL + 11}, 22 ${TAIL + 10}, 22 ${TAIL + 8} C 22 26, 30 15, 37 0 Z"/></svg><div class="chat-body"><strong></strong><p></p><div class="chat-choices"></div></div>`;
    chat.querySelector("strong").textContent = title;
    chat.querySelector("p").textContent = text;
    const before = document.activeElement;
    lift?.classList.add("guide-lift");
    this.root.inert = true;  // chưa trả lời xong thì không bấm hay Tab xuống trang được

    return new Promise((resolve) => {
      const started = performance.now();
      let closing = false, frame;
      const finish = async (value) => {
        if (closing) return;
        closing = true;
        this.open = null;
        this.root.inert = false;
        document.removeEventListener("keydown", keys, true);
        lift?.classList.remove("guide-lift");
        layer.classList.add("is-leaving");
        if (!this.still) await swirl(chat, false).finished.catch(() => {});
        cancelAnimationFrame(frame);
        layer.remove();
        if (before?.isConnected) before.focus({ preventScroll: true });
        resolve(value);
      };
      const keys = (event) => {
        if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); finish(null); }
      };
      for (const [value, label] of choices) {
        const button = make("button", "chat-choice", chat.querySelector(".chat-choices"));
        button.type = "button";
        button.textContent = label;
        button.addEventListener("click", () => finish(value));
      }
      // Bấm ra ngoài thì đóng. Không để cú bấm lọt xuống trang bên dưới.
      layer.addEventListener("click", (event) => {
        event.stopPropagation();
        if (event.target === layer || event.target === hole) finish(null);
      });
      document.addEventListener("keydown", keys, true);
      this.open = finish;

      const follow = (now) => {
        if (hole) {
          // Vùng tối khép dần từ mép màn hình vào sát thẻ.
          const t = this.still ? 1 : Math.min(1, (now - started) / 750), eased = 1 - (1 - t) ** 3;
          const box = spotlight.getBoundingClientRect(), from = 0.35 * Math.max(innerWidth, innerHeight);
          const side = (edge, goal) => `${mix(edge, goal, eased).toFixed(1)}px`;
          hole.style.left = side(-from, box.left - 10);
          hole.style.top = side(-from, box.top - 10);
          hole.style.width = side(innerWidth + 2 * from, box.width + 20);
          hole.style.height = side(innerHeight + 2 * from, box.height + 20);
        }
        if (target.isConnected) place(chat, target.getBoundingClientRect(), spotlight?.getBoundingClientRect());
        frame = requestAnimationFrame(follow);
      };
      follow(started);
      if (!this.still) swirl(chat, true);
      chat.querySelector(".chat-choice").focus({ preventScroll: true });
    });
  }

  // ---- Bong bóng suy nghĩ ----

  schedule(delay) {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      this.schedule(this.remind() ? HINT_EVERY_MS : QUIET_MS);
    }, delay);
  }

  /** Nhắc một nút đang hiện mà lâu chưa dùng. Trả về false nếu chưa phải lúc. */
  remind() {
    const busy = this.open || this.thought || document.hidden || document.body.classList.contains("is-recording-now")
      || this.root.querySelector(".is-open, .is-dragging, .is-dragging-plug, [aria-busy=true]")
      || performance.now() - this.touched < (document.activeElement?.matches("textarea, input[type=text]") ? TYPING_MS : QUIET_MS);
    if (busy) return false;
    const candidates = Object.keys(HINTS).filter((selector) => !this.hinted.has(selector)
      && Date.now() - (this.used[selector] ?? 0) > UNUSED_MS && visible(this.root.querySelector(selector)));
    if (!candidates.length) return true;
    const key = candidates[Math.floor(Math.random() * candidates.length)];
    this.hinted.add(key);
    this.think(this.root.querySelector(key), HINTS[key]);
    return true;
  }

  /** Các chấm nối nhau đi từ nút tới chỗ trống, rồi đám mây hiện lên ở đó. */
  think(target, text) {
    const layer = make("div", "thought", document.body);
    target.classList.add("is-held");
    layer.classList.toggle("theme-dark", this.isDark());
    const cloud = make("div", "thought-cloud", layer);
    const label = make("p", "", cloud);
    label.textContent = text;
    cloud.setAttribute("role", "status");
    const { offsetWidth: width, offsetHeight: height } = cloud;
    const from = target.getBoundingClientRect(), spot = this.findSpace(from, width, height);
    cloud.style.left = `${spot.x - width / 2}px`;
    cloud.style.top = `${spot.y - height / 2}px`;
    // Những cụm mây tròn dọc theo viền.
    const puffs = Math.round((width + height) / 26);
    for (let i = 0; i < puffs; i++) {
      const angle = i / puffs * Math.PI * 2, size = 34 + 12 * Math.sin(i * 2.4);
      const puff = make("i", "puff", cloud);
      Object.assign(puff.style, { width: `${size}px`, height: `${size}px`, animationDelay: `${-i * 0.37}s`,
        left: `${width / 2 + Math.cos(angle) * (width / 2 - 8) - size / 2}px`,
        top: `${height / 2 + Math.sin(angle) * (height / 2 - 6) - size / 2}px` });
    }
    // Từ mép nút tới mép mây.
    const cx = from.left + from.width / 2, cy = from.top + from.height / 2, angle = Math.atan2(spot.y - cy, spot.x - cx);
    const edge = (w, h) => Math.min(w / 2 / Math.max(1e-3, Math.abs(Math.cos(angle))), h / 2 / Math.max(1e-3, Math.abs(Math.sin(angle))));
    const start = edge(from.width, from.height) + 10, end = Math.hypot(spot.x - cx, spot.y - cy) - edge(width, height) - 16;
    const dots = Math.max(3, Math.round((end - start) / 30)), step = this.still ? 0 : 130;
    for (let i = 0; i < dots; i++) {
      const t = dots === 1 ? 0 : i / (dots - 1), size = 7 + 10 * t, along = mix(start, end, t);
      const bend = Math.sin(t * Math.PI) * 10;
      const dot = make("i", "thought-dot", layer);
      Object.assign(dot.style, { width: `${size}px`, height: `${size}px`, animationDelay: `${i * step}ms, ${i * step + 420}ms`,
        left: `${cx + Math.cos(angle) * along - Math.sin(angle) * bend - size / 2}px`,
        top: `${cy + Math.sin(angle) * along + Math.cos(angle) * bend - size / 2}px` });
    }
    cloud.style.animationDelay = `${dots * step}ms`;

    let gone = false;
    const vanish = () => {
      if (gone) return;
      gone = true;
      this.thought = null;
      clearTimeout(timer);
      target.classList.remove("is-held");
      target.removeEventListener("click", vanish);
      for (const part of layer.querySelectorAll("i, p")) {
        // Tan như mây: mỗi cụm trôi một hướng, phồng ra và mờ đi.
        part.animate([{ opacity: getComputedStyle(part).opacity },
          { opacity: 0, filter: "blur(9px)",
            transform: `translate(${(Math.random() - 0.35) * 70}px, ${-12 - Math.random() * 38}px) scale(${1.3 + Math.random() * 0.7})` }],
          { duration: this.still ? 1 : 650 + Math.random() * 350, easing: "ease-out", fill: "forwards" });
      }
      layer.classList.add("is-leaving");
      setTimeout(() => layer.remove(), this.still ? 0 : 1050);
    };
    const timer = setTimeout(vanish, dots * step + 400 + HINT_STAYS_MS);
    cloud.addEventListener("pointerenter", vanish);
    cloud.addEventListener("click", vanish);
    target.addEventListener("click", vanish);
    this.thought = vanish;
  }

  /** Chỗ gần nút nhất mà mây không đè lên thẻ hay nút nào, và đường chấm cũng ít chạy ngang qua chúng. */
  findSpace(from, width, height) {
    const taken = [...this.root.querySelectorAll(".floating-card, #active-record-card, #add-record-card, #draft-line, .title-display-font, button:not(.liquid-bubble)")]
      .filter(visible).map((element) => element.getBoundingClientRect());
    const cx = from.left + from.width / 2, cy = from.top + from.height / 2;
    // Nút nằm trong thẻ thì đường chấm đương nhiên đi qua thẻ đó.
    const crossed = taken.filter((box) => box.left > cx || box.right < cx || box.top > cy || box.bottom < cy);
    let best = null;
    for (let reach = 96; reach < 676; reach += 22) for (let i = 0; i < 24; i++) {
      const angle = i * Math.PI / 12;
      const x = cx + Math.cos(angle) * (reach + width / 2), y = cy + Math.sin(angle) * (reach + height / 2);
      const left = x - width / 2 - 20, right = x + width / 2 + 20, top = y - height / 2 - 20, bottom = y + height / 2 + 20;
      if (left < 0 || top < 0 || right > innerWidth || bottom > innerHeight) continue;
      const covered = taken.reduce((sum, box) => sum + Math.max(0, Math.min(right, box.right) - Math.max(left, box.left))
        * Math.max(0, Math.min(bottom, box.bottom) - Math.max(top, box.top)), 0);
      let blocked = 0;
      for (let t = 0.15; t < 1; t += 0.12) {
        const px = mix(cx, x, t), py = mix(cy, y, t);
        if (crossed.some((box) => px > box.left && px < box.right && py > box.top && py < box.bottom)) blocked++;
      }
      const cost = covered * 0.2 + blocked * 60 + reach;
      if (!best || cost < best.cost) best = { x, y, cost };
    }
    return best ?? { x: innerWidth / 2, y: innerHeight / 3 };
  }
}

/** Đặt bong bóng chat ở phía thoáng nhất, đuôi chạm vào mục tiêu; tránh che thẻ `keep`. */
function place(chat, box, keep = box) {
  const { offsetWidth: width, offsetHeight: height } = chat, cx = box.left + box.width / 2, cy = box.top + box.height / 2;
  const room = { top: Math.min(box.top, keep.top) - height, bottom: innerHeight - Math.max(box.bottom, keep.bottom) - height,
                 left: Math.min(box.left, keep.left) - width, right: innerWidth - Math.max(box.right, keep.right) - width };
  const side = chat.dataset.side ?? Object.keys(room).reduce((a, b) => (room[b] > room[a] ? b : a));
  chat.dataset.side = side;
  const upright = side === "top" || side === "bottom", gap = TAIL + 4;
  let x = upright ? cx - width / 2 : side === "left" ? box.left - gap - width : box.right + gap;
  let y = upright ? (side === "top" ? box.top - gap - height : box.bottom + gap) : cy - height / 2;
  x = clamp(x, 12, innerWidth - width - 12);
  y = clamp(y, 12, innerHeight - height - 12);
  // Gốc đuôi nằm trên cạnh hướng về mục tiêu, tránh hai góc bo; bong bóng bầu dục thì cạnh cong vào trong.
  const round = chat.classList.contains("is-round"), long = upright ? width : height, deep = upright ? height : width;
  const inset = long * (round ? 0.2 : 0.1) + 18, at = clamp(upright ? cx - x : cy - y, inset, long - inset);
  const dent = round ? deep / 2 * (1 - Math.sqrt(1 - (2 * at / long - 1) ** 2)) : 0;
  const [rootX, rootY] = { top: [at, height - dent], bottom: [at, dent], left: [width - dent, at], right: [dent, at] }[side];
  // Đầu đuôi chạm mép gần nhất của mục tiêu.
  const tip = { top: [cx - x, box.top - y - 4], bottom: [cx - x, box.bottom - y + 4],
                left: [box.left - x - 4, cy - y], right: [box.right - x + 4, cy - y] }[side];
  const turn = Math.atan2(tip[1] - rootY, tip[0] - rootX) - Math.PI / 2, reach = Math.hypot(tip[0] - rootX, tip[1] - rootY);
  const tail = chat.querySelector(".chat-tail");
  tail.style.left = `${rootX - 20}px`;
  tail.style.top = `${rootY}px`;
  tail.style.transform = `rotate(${turn}rad) scaleY(${(reach + 10) / (TAIL + 10)}) translateY(-10px)`;
  // Xoáy quanh đầu đuôi, như thể bong bóng được nhả ra từ nút.
  chat.style.transformOrigin = `${tip[0]}px ${tip[1]}px`;
  chat.style.left = `${x}px`;
  chat.style.top = `${y}px`;
}

/** Vào: xoáy ra và phóng to, lệch quá đà rồi đung đưa về thẳng. Ra: lấy đà, xoáy và thu về đầu đuôi. */
function swirl(chat, entering) {
  const pose = (turn, scale, opacity, offset) => ({ transform: `rotate(${turn}deg) scale(${scale})`, opacity, offset });
  return entering
    ? chat.animate([pose(-230, 0, 0, 0), pose(-60, 0.7, 1, 0.3), pose(17, 1.1, 1, 0.52), pose(-9, 0.96, 1, 0.68),
                    pose(4.5, 1.02, 1, 0.82), pose(-1.6, 1, 1, 0.92), pose(0, 1, 1, 1)],
                   { duration: 920, easing: "ease-out", fill: "backwards" })
    : chat.animate([pose(0, 1, 1, 0), pose(-10, 1.06, 1, 0.22), pose(110, 0.55, 1, 0.65), pose(270, 0, 0, 1)],
                   { duration: 460, easing: "ease-in", fill: "forwards" });
}
