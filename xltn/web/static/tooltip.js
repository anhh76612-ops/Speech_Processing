// Tooltip dùng chung cho mọi nút, hiện khi trỏ chuột hoặc khi tới nút bằng bàn phím.
import { TIPS } from "./texts.js";

const DELAY_MS = 380;
const WHAT = "button, a, input[type=range], [title], [data-tip]";

function textOf(element) {
  if (element.title) {  // tránh hiện thêm tooltip của trình duyệt
    element.dataset.tip = element.title;
    element.removeAttribute("title");
  }
  if (element.dataset.tip) return element.dataset.tip;
  const key = Object.keys(TIPS).find((selector) => element.matches(selector));
  return key ? TIPS[key] : element.getAttribute("aria-label");
}

export function setupTooltip(tooltip) {
  let timer, target = null;
  const hide = () => { clearTimeout(timer); target = null; tooltip.classList.remove("is-open"); };

  function show() {
    const text = textOf(target);
    if (!text || !target.isConnected) return;
    tooltip.textContent = text;
    tooltip.classList.toggle("theme-dark", Boolean(target.closest(".theme-dark")));
    const box = target.getBoundingClientRect(), { offsetWidth: width, offsetHeight: height } = tooltip;
    const above = box.top - height - 10, x = box.left + box.width / 2 - width / 2;
    tooltip.style.left = `${Math.max(8, Math.min(innerWidth - width - 8, x))}px`;
    tooltip.style.top = `${above > 8 ? above : box.bottom + 10}px`;
    tooltip.classList.add("is-open");
  }

  document.addEventListener("pointerover", (event) => {
    if (event.pointerType !== "mouse" || event.buttons) return;
    const next = event.target.closest(WHAT);
    if (next === target) return;
    hide();
    if (!next) return;
    target = next;
    textOf(next);
    timer = setTimeout(show, DELAY_MS);
  });
  document.addEventListener("focusin", (event) => {
    if (!event.target.matches(WHAT) || !event.target.matches(":focus-visible")) return;
    hide();
    target = event.target;
    show();
  });
  document.addEventListener("pointerdown", hide, true);
  document.addEventListener("focusout", hide);
  document.addEventListener("keydown", hide);
  addEventListener("blur", hide);
}
