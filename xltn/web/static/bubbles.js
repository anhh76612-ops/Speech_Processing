// Bong bóng xà phòng: viền co giãn theo các mode dao động của màng, diện tích không đổi,
// và vỡ dần từ điểm chạm. Vẽ bằng WebGL; nhãn vẫn là phần tử HTML bình thường.

const MODES = [2, 3, 4, 5];
const MAX_DROPS = 1500;
const BURST_SECONDS = 0.38;    // thời gian màng rách từ điểm chạm sang phía đối diện
const DROPLET_SECONDS = 0.75;  // giọt nước còn bay sau khi màng rách hết
const INFLATE_SECONDS = 0.6;
const STEP = 1 / 60;           // máy chậm thì tính nhiều bước mỗi khung hình, không để chuyển động chậm lại
const MAX_LAG = 0.1;           // vừa quay lại thẻ trình duyệt thì không tính bù cả quãng vắng mặt
const RESPAWN_SECONDS = 5;
const POP_STAGGER = 0.024;     // các bong bóng còn lại vỡ nối nhau

const QUAD_VERTEX = `
attribute vec2 corner;
uniform vec2 center, view;
uniform float extent;
varying vec2 p;
void main() {
  p = corner * extent;
  vec2 at = (center + p) / view * 2.0 - 1.0;
  gl_Position = vec4(at.x, -at.y, 0.0, 1.0);
}`;

const FILM_FRAGMENT = `
precision highp float;
varying vec2 p;
uniform float radius, base, time, seed, burst, opacity, dark, pixel, glow;
uniform vec2 modes[4];
uniform vec3 origin;

float hash(vec3 q) { q = fract(q * 0.3183099 + 0.1); q *= 17.0; return fract(q.x * q.y * q.z * (q.x + q.y + q.z)); }
float noise(vec3 q) {
  vec3 i = floor(q), f = fract(q); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 q) { return noise(q) * 0.55 + noise(q * 2.1 + 3.7) * 0.3 + noise(q * 4.3 + 9.1) * 0.15; }

// Giao thoa màng mỏng: màu theo quang trình, mỗi kênh một bước sóng.
vec3 film(float thickness, float facing) {
  float path = 2.0 * 1.33 * thickness * sqrt(1.0 - (1.0 - facing * facing) / 1.77);
  return 0.5 - 0.5 * cos(6.28318 * path / vec3(650.0, 532.0, 450.0));
}

// Phản chiếu nguồn sáng: vệt cong theo mặt cầu, quanh góc at, cách tâm reach.
float gleam(vec3 n, float at, float reach, vec2 size) {
  float turn = abs(mod(atan(n.y, n.x) - at + 3.14159, 6.28318) - 3.14159);
  vec2 d = vec2(turn * reach, abs(length(n.xy) - reach)) / size;
  return exp(-pow(d.x, 4.0) - d.y * d.y * 1.6);
}

// Màng còn lại hay đã rách, và độ gần mép rách.
vec2 torn(vec3 n) {
  if (burst < 0.0) return vec2(1.0, 0.0);
  float ragged = (fbm(n * 5.0 + seed) - 0.5) * 0.75 + (noise(n * 19.0 + seed) - 0.5) * 0.16;
  float ahead = acos(clamp(dot(n, origin), -1.0, 1.0)) + ragged * smoothstep(0.0, 0.5, burst) - burst;
  return vec2(smoothstep(0.0, 0.03, ahead), exp(-abs(ahead) * 16.0));
}

vec4 layer(vec3 n, float front) {
  float facing = abs(n.z), fresnel = pow(1.0 - facing, 3.0);
  vec3 q = vec3(n.xy * 1.5, n.z + seed);
  float swirl = fbm(q + vec3(time * 0.05, -time * 0.09, fbm(q * 1.7 + time * 0.06) * 1.6));
  // Màng dày dần về đáy vì nước chảy xuống.
  vec3 tint = film(230.0 + 300.0 * swirl + 130.0 * n.y, facing);
  float light = gleam(n, -2.3, 0.7, vec2(0.34, 0.1)) + 0.7 * gleam(n, -1.55, 0.72, vec2(0.1, 0.07))
              + 0.55 * gleam(n, 0.75, 0.78, vec2(0.3, 0.06));
  float rimlight = smoothstep(0.86, 0.97, length(n.xy)) * (0.35 + 0.65 * pow(abs(dot(normalize(n.xy + 1e-4), vec2(0.75, -0.66))), 3.0));
  vec3 color = mix(mix(vec3(0.72, 0.84, 0.97), tint, 0.62), tint * 1.15, dark);
  float alpha = mix(0.10 + 0.62 * fresnel, 0.07 + 0.66 * fresnel, dark) * (0.6 + 0.6 * swirl);
  float shine = clamp((light * 0.8 + rimlight * 0.75) * front, 0.0, 1.0);
  color = mix(color, mix(vec3(1.0), tint, mix(0.05, 0.22, dark)), mix(smoothstep(0.0, 0.3, shine), shine, dark));
  alpha = max(alpha, shine * mix(0.95, 0.85, dark));
  color = mix(color, color * color * 1.25, glow * 0.45);
  alpha = min(1.0, alpha * (1.0 + 0.7 * glow));
  vec2 state = torn(n);
  // Mép rách dồn nước lại nên sáng hơn trên nền tối, đậm hơn trên nền sáng.
  color = mix(color, mix(vec3(0.36, 0.55, 0.75), vec3(1.0), dark), state.y * 0.8);
  alpha = max(alpha, state.y * 0.75) * state.x;
  return vec4(color, alpha);
}

void main() {
  float angle = atan(p.y, p.x), r = base;
  for (int i = 0; i < 4; i++) { float k = float(i + 2) * angle; r += modes[i].x * cos(k) + modes[i].y * sin(k); }
  float rr = length(p) / (radius * r);
  float edge = pixel / (radius * r);
  float inside = 1.0 - smoothstep(1.0 - edge, 1.0 + edge, rr);
  if (inside <= 0.0) discard;
  float s = min(rr, 0.9995);
  vec2 dir = length(p) > 0.001 ? normalize(p) : vec2(0.0);
  vec3 n = vec3(dir * s, sqrt(1.0 - s * s));
  vec4 back = layer(vec3(n.xy, -n.z), 0.25), face = layer(n, 1.0);
  back.a *= 0.5;
  float a = face.a + back.a * (1.0 - face.a);
  vec3 premultiplied = face.rgb * face.a + back.rgb * back.a * (1.0 - face.a);
  gl_FragColor = vec4(premultiplied, a) * inside * opacity;
}`;

const DROP_VERTEX = `
attribute vec4 drop;
uniform vec2 view;
uniform float scale;
varying float life;
void main() {
  life = drop.w;
  gl_Position = vec4(drop.x / view.x * 2.0 - 1.0, 1.0 - drop.y / view.y * 2.0, 0.0, 1.0);
  gl_PointSize = max(1.5, drop.z * scale);
}`;

const DROP_FRAGMENT = `
precision mediump float;
varying float life;
uniform float dark;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float d = dot(q, q);
  if (d > 1.0) discard;
  float shine = smoothstep(0.35, 0.0, length(q + vec2(0.3, 0.35)));
  vec3 color = mix(mix(vec3(0.5, 0.68, 0.86), vec3(0.8, 0.88, 0.96), dark), vec3(1.0), shine);
  float a = life * (1.0 - d * d) * mix(0.8, 0.9, dark);
  gl_FragColor = vec4(color * a, a);
}`;

function program(gl, vertex, fragment) {
  const linked = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(linked, shader);
  }
  gl.linkProgram(linked);
  if (!gl.getProgramParameter(linked, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(linked));
  const uniforms = {};
  for (let i = 0; i < gl.getProgramParameter(linked, gl.ACTIVE_UNIFORMS); i++) {
    const { name } = gl.getActiveUniform(linked, i);
    uniforms[name.replace("[0]", "")] = gl.getUniformLocation(linked, name);
  }
  return { linked, uniforms };
}

export class Membrane {
  /** Viền r(θ) = base + Σ aₙcos nθ + bₙsin nθ, tính theo bán kính lúc tròn. */
  constructor() {
    this.shape = MODES.map(() => [0, 0]);
    this.speed = MODES.map(() => [0, 0]);
  }

  // Diện tích là π(base² + ½Σ(a² + b²)), nên chọn base như sau thì nó luôn bằng π.
  get base() {
    return Math.sqrt(1 - this.shape.reduce((sum, [a, b]) => sum + a * a + b * b, 0) / 2);
  }

  radius(angle) {
    return this.shape.reduce((r, [a, b], i) =>
      r + a * Math.cos(MODES[i] * angle) + b * Math.sin(MODES[i] * angle), this.base);
  }

  /** Ấn vào (push > 0) hoặc kéo ra (push < 0) tại một hướng. */
  press(angle, push) {
    MODES.forEach((n, i) => {
      this.speed[i][0] -= push * Math.cos(n * angle) / n;
      this.speed[i][1] -= push * Math.sin(n * angle) / n;
    });
  }

  step(dt, stiffness = 46, damping = 2.8) {
    MODES.forEach((n, i) => {
      // Sức căng mặt ngoài: mode bậc cao cứng hơn, ω² tỉ lệ n(n² − 1) (Rayleigh).
      const spring = stiffness * n * (n * n - 1) / 6, drag = damping * n / 2;
      for (const axis of [0, 1]) {
        this.speed[i][axis] += (-spring * this.shape[i][axis] - drag * this.speed[i][axis]) * dt;
        this.shape[i][axis] += this.speed[i][axis] * dt;
      }
      const size = Math.hypot(...this.shape[i]), limit = 0.3 / n;
      if (size > limit) this.shape[i] = this.shape[i].map((x) => x * limit / size);
    });
  }
}

class Bubble {
  constructor(element, index, speed) {
    this.element = element;
    this.index = index;
    this.seed = 3.1 + index * 7.77;
    this.phase = index * 1.37;
    this.membrane = new Membrane();
    this.offset = [0, 0];
    this.glow = 0;
    this.tilt = this.swing = 0;
    const angle = 0.5 + index * 1.32, pace = speed.start + (index % 3) * speed.start * 0.22;
    this.velocity = [Math.cos(angle) * pace, Math.sin(angle) * pace];
    this.inflate(index * 0.045);
    element.addEventListener("pointerenter", (event) => { this.hovered = event.pointerType === "mouse"; });
    element.addEventListener("pointerleave", () => { this.hovered = false; });
  }

  inflate(delay = 0) {
    this.age = -delay;
    this.burst = null;
    this.popIn = this.respawnIn = null;
    this.hovered = false;
    this.element.classList.remove("is-popping");
    this.element.style.visibility = "";
  }

  get live() { return !this.burst; }

  /** Đang được trỏ vào hoặc đang được giải thích thì đứng yên cho người dùng bấm. */
  get held() { return this.hovered || this.element.classList.contains("is-held"); }

  get size() {  // phồng lên, hơi quá cỡ rồi co về
    const t = Math.min(1, Math.max(0, this.age / INFLATE_SECONDS)) - 1;
    return (t === -1 ? 0 : 1 + 2.2 * t ** 3 + 1.2 * t ** 2) * (1 + 0.08 * this.glow);
  }

  measure() {
    const { offsetLeft, offsetTop, offsetWidth } = this.element;
    this.radius = offsetWidth / 2;
    this.home = [offsetLeft + this.radius, offsetTop + this.radius];
  }

  get center() { return [this.home[0] + this.offset[0], this.home[1] + this.offset[1]]; }
  set center([x, y]) { this.offset = [x - this.home[0], y - this.home[1]]; }

  place() {
    const [x, y] = this.offset;
    this.element.style.setProperty("--bx", `${x.toFixed(1)}px`);
    this.element.style.setProperty("--by", `${y.toFixed(1)}px`);
    this.element.style.setProperty("--bscale", this.size.toFixed(3));
    this.element.style.setProperty("--tilt", `${this.tilt.toFixed(1)}deg`);
  }
}

/**
 * Bong bóng trôi tự do trong `stage`: nảy ở mép màn hình, lõm khi chạm nhau, vỡ khi va mạnh
 * hoặc đụng vào `obstacles()`, rồi 5 giây sau hiện lại ở chỗ trống. CSS quyết định vị trí đầu
 * và cỡ; lớp này lo chuyển động và vẽ màng lên `canvas`. Không có WebGL thì giữ màng bằng CSS.
 *
 * Vật cản có `sharp` thì chạm nhẹ cũng vỡ, có `soft` thì chỉ nảy ra, có `shy` thì bong bóng né ra từ ngần ấy px. `onCrash(bubble)` báo khi vỡ vì va chạm.
 * `--tilt` là góc nghiêng của vật nằm trong bong bóng, đung đưa theo quán tính như con lắc.
 * `wobble` là độ lắc của màng khi trôi, 1 là như trang chính.
 * `speed` tính bằng px mỗi giây: { start, min, max, sway }.
 */
export class Bubbles {
  constructor(stage, canvas, { speed, edge, wobble = 1, obstacles = () => [], isDark = () => false, still = false, onCrash, signal }) {
    Object.assign(this, { stage, canvas, speed, edge, wobble, obstacles, isDark, still, onCrash, time: 0, drops: [] });
    this.bubbles = [...stage.querySelectorAll(".liquid-bubble")]
      .map((element, i) => new Bubble(element, i, speed));
    try { this.prepare(); }
    catch (error) { console.warn("Vẽ bong bóng bằng CSS:", error.message); this.gl = null; }
    stage.classList.toggle("has-webgl", Boolean(this.gl));
    const observer = new ResizeObserver(() => this.resize());
    observer.observe(canvas);
    signal?.addEventListener("abort", () => { observer.disconnect(); this.stop(); this.gl?.getExtension("WEBGL_lose_context")?.loseContext(); });
    this.resize();
  }

  prepare() {
    const gl = this.gl = this.canvas.getContext("webgl", { premultipliedAlpha: true });
    if (!gl) throw new Error("trình duyệt không có WebGL");
    this.film = program(gl, QUAD_VERTEX, FILM_FRAGMENT);
    this.spray = program(gl, DROP_VERTEX, DROP_FRAGMENT);
    this.quad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.dropBuffer = gl.createBuffer();
    this.dropData = new Float32Array(MAX_DROPS * 4);
  }

  resize() {
    this.width = this.canvas.clientWidth;
    this.height = this.canvas.clientHeight;
    if (!this.width || !this.height) return;
    this.ratio = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(this.width * this.ratio);
    this.canvas.height = Math.round(this.height * this.ratio);
    this.bubbles.forEach((bubble) => { bubble.measure(); bubble.place(); });
    this.draw();
  }

  /** Thổi mọi bong bóng, dùng khi mở trang hoặc quay về trang chính. */
  inflate() {
    this.drops = [];
    this.bubbles.forEach((bubble) => {
      bubble.inflate(bubble.index * 0.045);
      bubble.offset = [0, 0];  // chỗ trong thiết kế, chắc chắn không đè lên nút nào
      if (this.still) bubble.age = INFLATE_SECONDS;
    });
    this.resize();
    if (!this.still) this.start();
  }

  /** Hiện mọi bong bóng ở chỗ trống ngẫu nhiên. */
  scatter() {
    this.resize();
    this.bubbles.forEach((bubble) => {
      this.respawn(bubble, this.obstacles());
      if (this.still) bubble.age = INFLATE_SECONDS;
      bubble.place();
    });
    this.draw();
    if (!this.still) this.start();
  }

  start() {
    if (this.frame) return;
    let last = performance.now();
    const tick = (now) => {
      const lag = Math.min(MAX_LAG, Math.max(0, now - last) / 1000), steps = Math.ceil(lag / STEP);
      for (let i = 0; i < steps; i++) this.step(lag / steps);
      last = now;
      this.draw();
      this.frame = this.busy ? requestAnimationFrame(tick) : null;
    };
    this.frame = requestAnimationFrame(tick);
  }

  stop() {
    cancelAnimationFrame(this.frame);
    this.frame = null;
  }

  // Khi mọi bong bóng đã vỡ và không cái nào chờ hiện lại thì ngừng vẽ.
  get busy() {
    return this.drops.length > 0
      || this.bubbles.some((bubble) => bubble.live || !bubble.burst.finished || bubble.respawnIn !== null);
  }

  /** Làm vỡ hết để rời trang chính, bắt đầu từ bong bóng được bấm (nếu có). */
  popAll(first, clientX, clientY) {
    for (const bubble of this.bubbles) {
      bubble.respawnIn = null;
      if (bubble.element !== first && bubble.live) bubble.popIn = POP_STAGGER * (bubble.index + 1);
    }
    const chosen = this.bubbles.find((bubble) => bubble.element === first);
    if (chosen) {
      const box = this.canvas.getBoundingClientRect(), [cx, cy] = chosen.center;
      this.pop(chosen, clientX - box.left - cx, clientY - box.top - cy);
    }
    if (this.still) this.bubbles.forEach((bubble) => this.pop(bubble));
  }

  /** Làm vỡ từ điểm (x, y) tính từ tâm bong bóng. */
  pop(bubble, x = -bubble.radius, y = bubble.radius * 0.1) {
    if (!bubble.live) return;
    bubble.popIn = null;
    bubble.element.classList.toggle("is-popping", !this.gl);
    if (this.gl) bubble.element.style.visibility = "hidden";
    if (this.still || !this.gl) { bubble.burst = { finished: true }; this.draw(); return; }
    let length = Math.hypot(x, y) / bubble.radius;
    if (!(length > 0.05 && length < 1.3)) { x = -bubble.radius; y = 0; length = 1; }  // bấm bằng bàn phím
    // Đưa điểm rách ra gần viền để thấy vết rách chạy ngang qua màng.
    const scale = Math.max(0.8, Math.min(0.96, length)) / length / bubble.radius;
    x *= scale; y *= scale;
    bubble.membrane.press(Math.atan2(y, x), 4);
    bubble.burst = { angle: 0, origin: [x, y, Math.sqrt(1 - x * x - y * y)] };
  }

  step(dt) {
    this.time += dt;
    const blocks = this.obstacles();
    for (const bubble of this.bubbles) {
      if (bubble.popIn !== null && (bubble.popIn -= dt) <= 0) this.pop(bubble);
      if (bubble.respawnIn !== null && (bubble.respawnIn -= dt) <= 0) this.respawn(bubble, blocks);
      if (!bubble.live) { if (!bubble.burst.finished) this.tear(bubble, dt); continue; }
      bubble.age += dt;
      bubble.glow += ((bubble.hovered ? 1 : 0) - bubble.glow) * Math.min(1, dt * 10);
      this.drift(bubble, dt);
    }
    this.collide(blocks, dt);
    for (const bubble of this.bubbles) {
      if (!bubble.live) continue;
      bubble.membrane.step(dt);
      bubble.place();
    }
    this.drops = this.drops.filter((drop) => (drop.age += dt) < drop.span);
    const drag = Math.exp(-2.6 * dt);
    for (const drop of this.drops) {
      drop.vx *= drag; drop.vy = drop.vy * drag + drop.weight * dt;
      drop.x += drop.vx * dt; drop.y += drop.vy * dt;
    }
  }

  drift(bubble, dt) {
    const t = this.time, { phase, radius, membrane, velocity, offset } = bubble, { min, max, sway } = this.speed;
    // Luồng khí không đều làm màng lắc: mỗi mode hai nhịp lệch nhau, đẩy theo từng đợt mạnh yếu.
    const gust = 0.65 + 0.35 * Math.sin(t * 0.9 + phase * 2.1);
    MODES.forEach((n, i) => {
      const push = 9 * this.wobble * gust / n, slow = 4.4 + 1.7 * i, fast = 7.9 + 3.1 * i;
      membrane.speed[i][0] += push * (Math.sin(t * slow + phase * n) + 0.5 * Math.sin(t * fast + phase)) * dt;
      membrane.speed[i][1] += push * (Math.cos(t * slow * 0.87 + phase * (n + 1.3)) + 0.5 * Math.cos(t * fast * 1.13)) * dt;
    });
    // Vật bên trong đung đưa: bị quán tính kéo ngược hướng bong bóng, cộng thêm luồng khí.
    const pull = -26 * bubble.tilt - 1.5 * bubble.swing - 0.9 * velocity[0] + 260 * gust * Math.sin(t * 1.9 + phase);
    bubble.swing += pull * dt;
    bubble.tilt += bubble.swing * dt;
    if (bubble.held) return;
    const push = [Math.sin(t * 0.68 + phase) * sway, Math.cos(t * 0.61 + phase) * sway];
    velocity[0] += push[0] * dt; velocity[1] += push[1] * dt;
    const pace = Math.hypot(...velocity) || 1;
    const wanted = pace > max ? Math.max(max, pace * (1 - 2 * dt)) : pace < min ? pace * (1 + 5 * dt) : pace;
    velocity[0] *= wanted / pace; velocity[1] *= wanted / pace;
    // Trôi về hướng nào thì màng bị kéo dài nhẹ theo hướng đó.
    membrane.press(Math.atan2(velocity[1], velocity[0]), -1.3 * this.wobble * dt);
    const center = bubble.center, size = [this.width, this.height];
    for (const axis of [0, 1]) {
      offset[axis] += velocity[axis] * dt;
      const low = this.edge + radius - center[axis], high = center[axis] + radius + this.edge - size[axis];
      if (low > 0 && velocity[axis] < 0 || high > 0 && velocity[axis] > 0) {
        // Chạm mép màn hình: bẹp vào phía đó rồi nảy ra.
        const side = low > 0 ? -1 : 1;
        membrane.press(axis ? side * Math.PI / 2 : (side < 0 ? Math.PI : 0), Math.abs(velocity[axis]) / radius * 2.6);
        velocity[axis] *= -1;
      }
      if (low > 0) offset[axis] += low; else if (high > 0) offset[axis] -= high;
    }
  }

  collide(blocks, dt) {
    const live = this.bubbles.filter((bubble) => bubble.live && bubble.age > 0);
    // Lúc mới thổi, các nút còn đang trượt về chỗ nên chưa tính va chạm với chúng.
    for (const bubble of live) for (const block of bubble.age > INFLATE_SECONDS ? blocks : []) {
      const [cx, cy] = bubble.center, [dx, dy] = nearest(block, cx, cy);
      const angle = Math.atan2(dy, dx);
      const depth = bubble.radius * bubble.size * bubble.membrane.radius(angle) - Math.hypot(dx, dy);
      if (block.shy && depth > -block.shy && depth <= 0 && !bubble.held) {
        const push = (1 + depth / block.shy) * 90 * dt;
        bubble.velocity[0] -= Math.cos(angle) * push;
        bubble.velocity[1] -= Math.sin(angle) * push;
      }
      if (depth <= 0) continue;
      bubble.membrane.press(angle, depth / bubble.radius * 120 * dt);
      bubble.velocity[0] -= Math.cos(angle) * depth * 60 * dt;
      bubble.velocity[1] -= Math.sin(angle) * depth * 60 * dt;
      if (block.sharp || (!block.soft && depth > bubble.radius * 0.12)) this.crash(bubble, angle);
    }
    for (let i = 0; i < live.length; i++) for (let j = i + 1; j < live.length; j++) {
      const a = live[i], b = live[j];
      if (!a.live || !b.live) continue;
      const [ax, ay] = a.center, [bx, by] = b.center;
      const angle = Math.atan2(by - ay, bx - ax), back = angle + Math.PI;
      const overlap = a.radius * a.size * a.membrane.radius(angle) + b.radius * b.size * b.membrane.radius(back)
                    - Math.hypot(bx - ax, by - ay);
      if (overlap <= 0) continue;
      // Hai màng ép vào nhau: lõm ở chỗ chạm và đẩy nhau ra; ép quá sâu thì vỡ cả hai.
      const force = overlap * 60 * dt;
      a.velocity[0] -= Math.cos(angle) * force; a.velocity[1] -= Math.sin(angle) * force;
      b.velocity[0] += Math.cos(angle) * force; b.velocity[1] += Math.sin(angle) * force;
      a.membrane.press(angle, overlap / a.radius * 130 * dt);
      b.membrane.press(back, overlap / b.radius * 130 * dt);
      if (overlap > Math.min(a.radius, b.radius) * 0.2) { this.crash(a, angle); this.crash(b, back); }
    }
  }

  crash(bubble, angle) {
    if (bubble.held) return;  // đang được trỏ vào thì giữ yên để còn bấm
    this.pop(bubble, Math.cos(angle) * bubble.radius, Math.sin(angle) * bubble.radius);
    bubble.respawnIn = RESPAWN_SECONDS;
    this.onCrash?.(bubble);
  }

  respawn(bubble, blocks) {
    const { radius } = bubble, margin = this.edge + 10;
    let best = -Infinity;
    bubble.offset = [0, 0];
    // Thử nhiều chỗ, dừng khi đủ thoáng; màn hình chật thì lấy chỗ thoáng nhất.
    for (let attempt = 0; attempt < 90 && best < margin; attempt++) {
      const x = margin + radius + Math.random() * Math.max(30, this.width - 2 * (radius + margin));
      const y = margin + radius + Math.random() * Math.max(30, this.height - 2 * (radius + margin));
      const gaps = [...blocks.map((block) => Math.hypot(...nearest(block, x, y)) - radius),
                    ...this.bubbles.filter((other) => other !== bubble && other.live)
                      .map((other) => Math.hypot(x - other.center[0], y - other.center[1]) - radius - other.radius)];
      const gap = Math.min(margin, ...gaps);
      if (gap > best) { best = gap; bubble.center = [x, y]; }
    }
    const angle = Math.random() * Math.PI * 2;
    bubble.velocity = [Math.cos(angle) * this.speed.start, Math.sin(angle) * this.speed.start];
    bubble.membrane = new Membrane();
    bubble.inflate();
  }

  tear(bubble, dt) {
    const { burst, radius, membrane } = bubble, before = burst.angle;
    if (before > Math.PI + 0.6) {
      burst.finished = true;
      return;
    }
    membrane.step(dt);
    burst.angle += (Math.PI + 0.7) / BURST_SECONDS * dt;
    const [ox, oy, oz] = burst.origin, [cx, cy] = bubble.center;
    // Hai trục vuông góc với hướng rách, để rải giọt dọc theo vòng mép rách.
    const flat = Math.hypot(ox, oy), u = [-oy / flat, ox / flat, 0], v = [-oz * u[1], oz * u[0], ox * u[1] - oy * u[0]];
    const front = Math.min(Math.PI, burst.angle), sine = Math.sin(front), cosine = Math.cos(front);
    const expected = (0.25 + sine) * radius * 15 * dt;
    const count = Math.floor(expected) + (Math.random() < expected % 1 ? 1 : 0);
    for (let i = 0; i < count && this.drops.length < MAX_DROPS; i++) {
      const turn = Math.random() * Math.PI * 2, c = Math.cos(turn), s = Math.sin(turn);
      const ring = [0, 1, 2].map((k) => u[k] * c + v[k] * s);
      const x = burst.origin[0] * cosine + ring[0] * sine, y = burst.origin[1] * cosine + ring[1] * sine;
      // Mép rách kéo giọt theo hướng nó chạy, cộng một chút văng ra ngoài.
      const along = [-burst.origin[0] * sine + ring[0] * cosine, -burst.origin[1] * sine + ring[1] * cosine];
      const r = radius * membrane.radius(Math.atan2(y, x)), pace = radius * (1.1 + Math.random() * 1.9);
      this.drops.push({
        x: cx + x * r, y: cy + y * r,
        vx: along[0] * pace + x * radius * 0.8 + (Math.random() - 0.5) * radius * 0.8,
        vy: along[1] * pace + y * radius * 0.8 + (Math.random() - 0.5) * radius * 0.8,
        size: radius * (0.007 + 0.026 * Math.random() ** 5), weight: radius * (1.2 + Math.random() * 1.6),
        age: 0, span: DROPLET_SECONDS * (0.35 + 0.65 * Math.random()),
      });
    }
  }

  /** Ảnh hiện tại trên canvas 2D, để chép cảnh khi chuyển sáng tối. */
  snapshot() {
    this.draw();
    const copy = document.createElement("canvas");
    copy.width = this.canvas.width; copy.height = this.canvas.height;
    copy.className = this.canvas.className;
    copy.getContext("2d").drawImage(this.canvas, 0, 0);
    return copy;
  }

  draw() {
    if (!this.gl) return;
    const { gl, film, spray } = this, dark = this.isDark() ? 1 : 0;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(film.linked);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
    const corner = gl.getAttribLocation(film.linked, "corner");
    gl.enableVertexAttribArray(corner);
    gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
    gl.uniform2f(film.uniforms.view, this.width, this.height);
    gl.uniform1f(film.uniforms.time, this.time * 1.8);
    gl.uniform1f(film.uniforms.dark, dark);
    gl.uniform1f(film.uniforms.pixel, 1 / this.ratio);
    for (const bubble of this.bubbles) {
      const { size } = bubble;
      if (!bubble.radius || size <= 0 || bubble.burst?.finished) continue;
      const u = film.uniforms;
      gl.uniform2f(u.center, ...bubble.center);
      gl.uniform1f(u.extent, bubble.radius * size * 1.4);
      gl.uniform1f(u.radius, bubble.radius * size);
      gl.uniform1f(u.base, bubble.membrane.base);
      gl.uniform2fv(u.modes, bubble.membrane.shape.flat());
      gl.uniform1f(u.seed, bubble.seed);
      gl.uniform1f(u.glow, bubble.glow);
      gl.uniform1f(u.opacity, Math.min(1, size * 1.5));
      gl.uniform1f(u.burst, bubble.burst ? bubble.burst.angle : -1);
      gl.uniform3f(u.origin, ...(bubble.burst?.origin ?? [0, 0, 1]));
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    if (!this.drops.length) return;
    this.drops.forEach((drop, i) =>
      this.dropData.set([drop.x, drop.y, drop.size * 2, Math.sqrt(1 - drop.age / drop.span)], i * 4));
    gl.useProgram(spray.linked);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.dropBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.dropData.subarray(0, this.drops.length * 4), gl.DYNAMIC_DRAW);
    const drop = gl.getAttribLocation(spray.linked, "drop");
    gl.enableVertexAttribArray(drop);
    gl.vertexAttribPointer(drop, 4, gl.FLOAT, false, 0, 0);
    gl.uniform2f(spray.uniforms.view, this.width, this.height);
    gl.uniform1f(spray.uniforms.scale, this.ratio);
    gl.uniform1f(spray.uniforms.dark, dark);
    gl.drawArrays(gl.POINTS, 0, this.drops.length);
  }
}

/** Vectơ từ (x, y) tới điểm gần nhất của vật cản: { x, y, radius } hoặc { left, top, right, bottom }. */
function nearest(block, x, y) {
  if (block.radius) {
    const dx = block.x - x, dy = block.y - y, far = Math.hypot(dx, dy) || 1;
    const share = Math.max(0, far - block.radius) / far;
    return [dx * share, dy * share];
  }
  return [Math.max(block.left, Math.min(block.right, x)) - x, Math.max(block.top, Math.min(block.bottom, y)) - y];
}
