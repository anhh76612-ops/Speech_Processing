export const endpoints = {
  auto: "/api/analyze",
  general: "/api/classify",
  bird: "/api/classify/bird",
  respiratory: "/api/classify/respiratory",
};

const percent = (score) => Math.round(score * 100) + "%";
const seconds = (value) => Number(value.toFixed(2)).toLocaleString("vi") + " s";

export function showResults(output, mode, result, selectMode, automatic) {
  output.replaceChildren();
  let container = output;
  function row(text, score, event) {
    const line = document.createElement("p");
    line.textContent = text;
    if (score != null) {
      const value = document.createElement("b");
      value.textContent = percent(score);
      line.append(value);
    }
    if (event) {
      const bar = document.createElement("span");
      bar.className = "event-interval";
      bar.style.left = (100 * event.start / result.duration) + "%";
      bar.style.width = (100 * (event.end - event.start) / result.duration) + "%";
      line.append(bar);
    }
    container.append(line);
  }

  if (mode === "respiratory") {
    if (automatic?.events.length && !automatic.suggestions.includes("respiratory")) {
      row("Chế độ Tự động chỉ nhận thấy các âm khác. Hãy dùng bản ghi hô hấp riêng để tránh kết quả sai.");
      container = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Xem dự đoán của mô hình hô hấp";
      container.append(summary);
      output.append(container);
    }
    row(result.sure ? result.label : "Chưa đủ độ tin cậy", result.score);
    row("Cửa sổ nổi bật từ " + seconds(result.peak_seconds));
    row(result.disclaimer);
    return;
  }
  if (mode === "general") {
    row(result.sure ? result.label : "Có thể là " + result.label, result.score);
    row("Các ứng viên · " + result.candidates.join(", "));
  }
  if (mode === "auto") {
    if (!result.events.length) row("Chưa có sự kiện vượt ngưỡng nhận diện.");
    for (const event of result.events) {
      row(event.label + " · " + seconds(event.start) + " – " + seconds(event.end), event.score, event);
    }
    row("ESC-50 · " + result.general.label, result.general.score);
    if (result.warning) row(result.warning);
  }
  const birds = mode === "bird" ? result.detected : result.birds;
  if (birds) {
    if (!birds.length && !result.warning && (mode === "bird" || result.events.some(e => e.key === "bird"))) {
      row("Chưa xác định được loài chim đủ tin cậy.");
    }
    for (const bird of birds) {
      row(bird.label + " · cửa sổ từ " + seconds(bird.peak_seconds), bird.score);
    }
  }
  for (const suggestion of result.suggestions ?? []) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = suggestion === "bird" ? "Thử nhận diện loài chim" : "Phân tích hô hấp";
    button.onclick = () => selectMode(suggestion);
    output.append(button);
  }
}
