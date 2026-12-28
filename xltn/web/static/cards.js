// Ba thẻ chức năng nổi quanh bản ghi: kéo thả có quán tính, dây cắm rút ra cắm vào được.

const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
const grow = (box, by) => ({ left: box.left - by, right: box.right + by, top: box.top - by, bottom: box.bottom + by });
const inside = (box, x, y) => x >= box.left && x <= box.right && y >= box.top && y <= box.bottom;

/**
 * `size` là các khoảng cách riêng của từng bản giao diện (xem LAYOUTS trong app.js).
 * `dragging` là vị trí con trỏ khi đang kéo một giắc cắm, không kéo thì là null.
 * `central()` trả về thẻ ở giữa, `sliding()` cho biết thẻ đó có đang trượt không.
 */
export class Cards {
  constructor(root, { size, connected, central, sliding, onConnect, signal }) {
    Object.assign(this, { size, connected, central, sliding, onConnect, signal });
    this.dragging = null;
    const layer = root.querySelector(".floating-orbit-layer");
    this.stage = layer.parentElement;
    this.svg = root.querySelector("#orbit-wires-svg");
    this.dock = root.querySelector(".top-brand-dock");
    this.cards = [...root.querySelectorAll(".floating-card")].map((element) => {
      const key = element.dataset.wire, find = (id) => root.querySelector(`#wire-${id}`);
      const plug = element.querySelector(".card-plugin-btn");
      return { key, element, plug, x: 0, y: 0, vx: 0, vy: 0,
               top: plug.dataset.anchorSide === "top", right: plug.className.includes(" right-"),
               group: find(`group-${key}`), path: find(`path-${key}`), dots: [find(`dot-${key}-a`), find(`dot-${key}-b`)],
               pull: null, snap: null };
    });
    for (const card of this.cards) {
      this.makeDraggable(card);
      this.makePluggable(card);
      this.connect(card.key, connected[card.key]);
    }
    const tick = () => {
      if (signal.aborted) return;
      if (document.body.classList.contains("has-recorded")) this.drawWires();
      requestAnimationFrame(tick);
    };
    tick();
  }

  connect(key, on) {
    const card = this.cards.find((item) => item.key === key);
    this.connected[key] = on;
    if (!on) card.snap = null;
    card.group.classList.toggle("is-connected", on);
    card.plug.setAttribute("aria-pressed", String(on));
    this.onConnect?.(key, on);
  }

  makePluggable(card) {
    const { plug } = card, { signal } = this;
    let start = null, moved = 0;
    const near = (event, by) => {
      const central = this.central();
      return central && inside(grow(central.getBoundingClientRect(), by), event.clientX, event.clientY) && central;
    };
    plug.addEventListener("pointerdown", (event) => {
      event.stopPropagation();
      event.preventDefault();
      const [x, y] = card.offset ?? [0, 0];
      start = [event.clientX - x, event.clientY - y, event.clientX, event.clientY];
      moved = 0;
      card.pull = [x, y];
      plug.classList.add("is-dragging-plug");
      plug.setPointerCapture(event.pointerId);
    }, { signal });
    plug.addEventListener("pointermove", (event) => {
      if (!start) return;
      moved = Math.max(moved, Math.hypot(event.clientX - start[2], event.clientY - start[3]));
      card.pull = [event.clientX - start[0], event.clientY - start[1]];
      this.dragging = [event.clientX, event.clientY];
      this.central()?.classList.toggle("is-plug-target", Boolean(near(event, this.size.plugReach)));
    }, { signal });
    const finish = (event) => {
      if (!start) return;
      start = card.pull = this.dragging = null;
      plug.classList.remove("is-dragging-plug");
      this.central()?.classList.remove("is-plug-target");
      if (moved < 6) { this.connect(card.key, !this.connected[card.key]); return; }
      const target = near(event, this.size.plugReach + 2);
      if (!target) { this.connect(card.key, false); return; }
      // Cắm vào điểm gần nhất trên viền thẻ giữa.
      const box = target.getBoundingClientRect();
      let x = clamp(event.clientX, box.left, box.right), y = clamp(event.clientY, box.top, box.bottom);
      const gaps = [x - box.left, box.right - x, y - box.top, box.bottom - y];
      const side = gaps.indexOf(Math.min(...gaps));
      if (side === 0) x = box.left; else if (side === 1) x = box.right;
      else if (side === 2) y = box.top; else y = box.bottom;
      card.snap = [(x - box.left) / Math.max(1, box.width), (y - box.top) / Math.max(1, box.height)];
      this.connect(card.key, true);
    };
    plug.addEventListener("pointerup", finish, { signal });
    plug.addEventListener("pointercancel", finish, { signal });
    plug.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      this.connect(card.key, !this.connected[card.key]);
    }, { signal });
  }

  drawWires() {
    const { size } = this, area = this.stage.getBoundingClientRect();
    if (!area.width || !area.height || (size.holdWires && this.sliding())) return;
    this.svg.setAttribute("viewBox", `0 0 ${Math.round(area.width)} ${Math.round(area.height)}`);
    const central = this.central()?.getBoundingClientRect();
    const left = central ? central.left - area.left : 0, top = central ? central.top - area.top : 0;
    const cx = central ? left + central.width / 2 : area.width / 2;
    const cy = central ? top + central.height / 2 : area.height / 2;

    for (const card of this.cards) {
      const box = card.element.getBoundingClientRect();
      if (!box.width) continue;
      const x = box.left - area.left, y = box.top - area.top;
      // (ax, ay): chỗ dây ra khỏi thẻ. (restX, restY): chỗ giắc nằm khi chưa cắm.
      let ax, ay, restX, restY;
      if (card.top) {
        restX = card.right ? x + box.width - size.topPlug : x + size.topPlug;
        restY = y - size.topLift;
        ax = restX + (card.right ? -size.topCord : size.topCord);
        ay = y;
      } else {
        restX = x - size.sideGap; restY = y + size.sidePlug;
        ax = x; ay = y + size.sideCord;
      }
      const on = this.connected[card.key] && central?.width;
      let bx, by, turn;
      if (card.pull) {
        [bx, by] = [restX + card.pull[0], restY + card.pull[1]];
        turn = clamp((bx - ax) * size.plugSway, -24, 24);
      } else if (on) {
        if (!card.snap) {
          const dx = cx - x - box.width / 2, dy = cy - y - box.height / 2;
          bx = cx - (Math.abs(dx) > Math.abs(dy) * 0.65 ? Math.sign(dx) * central.width / 2 : dx * 0.25);
          by = cy - (Math.abs(dy) >= Math.abs(dx) * 0.65 ? Math.sign(dy) * central.height / 2 : dy * 0.25);
          card.snap = [(bx - left) / central.width, (by - top) / central.height];
        }
        bx = left + card.snap[0] * central.width;
        by = top + card.snap[1] * central.height;
        turn = Math.atan2(cy - by, cx - bx) * 180 / Math.PI + 90;
      } else {
        bx = restX; by = restY + (card.top ? 0 : size.hang);
        turn = card.top ? 0 : 8;
      }
      card.offset = [bx - restX, by - restY];
      card.plug.style.transform =
        `translate3d(${(bx - restX).toFixed(1)}px, ${(by - restY).toFixed(1)}px, 0) rotate(${turn.toFixed(1)}deg)`;

      // Dây chùng xuống: thõng khi đang kéo, cong chữ S hoặc chữ C khi đã cắm, vòng ngắn khi để không.
      const far = Math.hypot(bx - ax, by - ay), low = Math.max(ay, by), mix = (t) => ax + (bx - ax) * t;
      let curve;
      if (card.pull) {
        const sag = Math.max(size.dragSag, far * 0.44);
        curve = [mix(0.28), low + sag * 0.7, mix(0.72), low + sag];
      } else if (on && Math.abs(by - ay) > size.bendFrom) {
        const sag = Math.max(size.bendSag, far * 0.3);
        curve = [mix(0.32), ay + sag * 0.85, mix(0.68), by + sag * 0.65];
      } else if (on) {
        const sag = Math.max(size.curveSag, far * 0.38);
        curve = [mix(0.28), low + sag, mix(0.72), low + sag];
      } else {
        const [sag, first, second] = card.top ? size.restTop : size.restSide;
        curve = [ax - first, ay + sag, bx - second, by + sag * 0.55];
      }
      const [x1, y1, x2, y2] = curve.map((value) => value.toFixed(1));
      card.path.setAttribute("d", `M ${ax.toFixed(1)} ${ay.toFixed(1)} C ${x1} ${y1}, ${x2} ${y2}, ${bx.toFixed(1)} ${by.toFixed(1)}`);
      [[ax, ay], [bx, by]].forEach(([dotX, dotY], i) => {
        card.dots[i].setAttribute("cx", dotX.toFixed(1));
        card.dots[i].setAttribute("cy", dotY.toFixed(1));
      });
    }
  }

  makeDraggable(card) {
    const handle = card.element.querySelector(".floating-card-handle"), { signal } = this;
    let last = null, origin = null;
    handle.addEventListener("pointerdown", (event) => {
      cancelAnimationFrame(card.frame);
      card.vx = card.vy = 0;
      origin = [event.clientX - card.x, event.clientY - card.y];
      last = [event.clientX, event.clientY, performance.now()];
      card.element.classList.add("is-physics-active", "is-dragging");
      handle.setPointerCapture(event.pointerId);
    }, { signal });
    handle.addEventListener("pointermove", (event) => {
      if (!origin) return;
      const now = performance.now(), scale = 16 / Math.max(8, now - last[2]);
      card.vx = card.vx * 0.45 + (event.clientX - last[0]) * scale * 0.55;
      card.vy = card.vy * 0.45 + (event.clientY - last[1]) * scale * 0.55;
      last = [event.clientX, event.clientY, now];
      card.x = event.clientX - origin[0];
      card.y = event.clientY - origin[1];
      this.place(card);
    }, { signal });
    const release = () => {
      if (!origin) return;
      origin = null;
      card.element.classList.remove("is-dragging");
      const speed = Math.hypot(card.vx, card.vy), top = this.size.throwSpeed;
      if (speed > top) { card.vx *= top / speed; card.vy *= top / speed; }
      this.glide(card);
    };
    handle.addEventListener("pointerup", release, { signal });
    handle.addEventListener("pointercancel", release, { signal });
  }

  place(card) {
    card.element.style.transform = `translate3d(${card.x.toFixed(1)}px, ${card.y.toFixed(1)}px, 0)`;
  }

  /** Trượt theo quán tính, bật lại khi chạm mép màn hình, thẻ giữa, tiêu đề hoặc thẻ khác. */
  glide(card) {
    const { size, signal } = this;
    let frames = 0;
    const step = () => {
      if (signal.aborted) return;
      card.x += card.vx; card.y += card.vy;
      card.vx *= 0.92; card.vy *= 0.92;
      this.place(card);
      let hit = false;
      const wall = grow(this.stage.getBoundingClientRect(), -size.wallGap), box = card.element.getBoundingClientRect();
      const rebound = (speed, share, least) => Math.max(least, Math.abs(speed) * share);
      if (box.left < wall.left) { card.x += wall.left - box.left; card.vx = rebound(card.vx, 0.72, size.wallBounce); hit = true; }
      else if (box.right > wall.right) { card.x -= box.right - wall.right; card.vx = -rebound(card.vx, 0.72, size.wallBounce); hit = true; }
      if (box.top < wall.top) { card.y += wall.top - box.top; card.vy = rebound(card.vy, 0.72, size.wallBounce); hit = true; }
      else if (box.bottom > wall.bottom) { card.y -= box.bottom - wall.bottom; card.vy = -rebound(card.vy, 0.72, size.wallBounce); hit = true; }
      if (hit) this.place(card);

      const blocks = [[this.central(), size.centralGap], [this.dock, size.cardGap],
                      ...this.cards.filter((other) => other !== card).map((other) => [other.element, size.cardGap])];
      for (const [element, gap] of blocks) {
        if (!element) continue;
        const block = grow(element.getBoundingClientRect(), gap), own = card.element.getBoundingClientRect();
        const dx = Math.min(own.right, block.right) - Math.max(own.left, block.left);
        const dy = Math.min(own.bottom, block.bottom) - Math.max(own.top, block.top);
        if (dx <= 0 || dy <= 0) continue;
        hit = true;
        if (dx < dy) {
          const side = own.left + own.right < block.left + block.right ? -1 : 1;
          card.x += side * (dx + 2);
          card.vx = side * rebound(card.vx, 0.75, size.cardBounce);
        } else {
          const side = own.top + own.bottom < block.top + block.bottom ? -1 : 1;
          card.y += side * (dy + 2);
          card.vy = side * rebound(card.vy, 0.75, size.cardBounce);
        }
        this.place(card);
      }
      // Màn hình quá chật thì hai vật cản có thể đẩy qua đẩy lại mãi, nên giới hạn thời gian.
      if (++frames < 600 && (hit || Math.hypot(card.vx, card.vy) > 0.25)) card.frame = requestAnimationFrame(step);
      else card.vx = card.vy = 0;
    };
    card.frame = requestAnimationFrame(step);
  }
}
