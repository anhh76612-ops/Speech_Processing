// Ghi âm, đọc tệp WAV và đổi cao độ khi phát.

/** Đóng gói các khối mẫu float mono thành tệp WAV 16 bit. */
export function encodeWav(chunks, rate) {
  const samples = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const view = new DataView(new ArrayBuffer(44 + samples * 2));
  const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF"); view.setUint32(4, 36 + samples * 2, true); text(8, "WAVEfmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, rate, true); view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  text(36, "data"); view.setUint32(40, samples * 2, true);
  let at = 44;
  for (const chunk of chunks) for (const x of chunk) {
    view.setInt16(at, Math.max(-1, Math.min(1, x)) * 32767, true); at += 2;
  }
  return new Blob([view], { type: "audio/wav" });
}

/** Độ dài (giây) và hình dạng sóng: `count` mức từ 0 đến 1. */
export async function describe(blob, count) {
  const decoder = new OfflineAudioContext(1, 1, 44100);
  const decoded = await decoder.decodeAudioData(await blob.arrayBuffer());
  const samples = decoded.getChannelData(0), size = samples.length / count;
  const levels = Array.from({ length: count }, (_, i) => {
    let peak = 0;
    for (let at = Math.floor(i * size); at < (i + 1) * size; at++) peak = Math.max(peak, Math.abs(samples[at] ?? 0));
    return peak;
  });
  const top = Math.max(...levels, 1e-4);
  return { duration: decoded.duration, levels: levels.map((level) => level / top) };
}

/** Nối bộ đổi cao độ vào trình phát và trả về hàm chỉnh tỷ lệ. */
export async function connectPitch(player) {
  const context = new AudioContext();
  try {
    const module = context.audioWorklet.addModule(new URL("./pitch-worklet.js", import.meta.url));
    await Promise.all([module, context.resume()]);
    const shift = new AudioWorkletNode(context, "pitch-shift");
    context.createMediaElementSource(player).connect(shift).connect(context.destination);
    const pitch = shift.parameters.get("ratio");
    return (ratio) => pitch.setTargetAtTime(ratio, context.currentTime, 0.01);
  } catch (error) {
    await context.close();
    throw error;
  }
}

const worklet = URL.createObjectURL(new Blob([`
  registerProcessor("tap", class extends AudioWorkletProcessor {
    process([input]) { if (input[0]) this.port.postMessage(input[0].slice()); return true; }
  });`], { type: "text/javascript" }));

/**
 * Gửi PCM từng đoạn cho nhận dạng, giữ bản WAV để phát lại và phân loại.
 *
 * `clean`: nhờ trình duyệt lọc nhiễu và tăng âm. Có ích cho tiếng nói, nhưng xoá mất chính âm thanh
 * cần phân loại khi ghi tiếng động.
 */
export async function record({ clean, onText }) {
  const context = new AudioContext(), chunks = [];
  let stream, live;
  try {
    await context.audioWorklet.addModule(worklet);
    const node = new AudioWorkletNode(context, "tap");
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { noiseSuppression: clean, echoCancellation: clean, autoGainControl: false } });
    if (onText) live = streamSpeech(context.sampleRate, onText);
    node.port.onmessage = ({ data }) => {
      chunks.push(data);
      live?.push(data);
    };
    context.createMediaStreamSource(stream).connect(node);
  } catch (error) {
    live?.close();
    context.close();
    stream?.getTracks().forEach((track) => track.stop());
    throw error;
  }
  return {
    stop() {
      stream.getTracks().forEach((track) => track.stop());
      context.close();
      return { final: live?.finish(), blob: encodeWav(chunks, context.sampleRate) };
    },
  };
}

function streamSpeech(rate, onText) {
  const url = "/api/recognize/live";
  const source = new EventSource(url);
  const controller = new AbortController();
  let resolveFinal, timer;
  const result = new Promise((resolve) => { resolveFinal = resolve; });
  let key, pending = [], count = 0, sending = false, stopped = false;

  function close(text = null) {
    clearTimeout(timer);
    source.close();
    controller.abort();
    resolveFinal(text);
    pending = [];
  }

  source.onerror = () => close();
  source.addEventListener("ready", ({ data }) => {
    key = JSON.parse(data);
    send();
  });
  source.addEventListener("partial", ({ data }) => onText(JSON.parse(data)));
  source.addEventListener("final", ({ data }) => close(JSON.parse(data)));

  // Một POST mỗi lần để giữ đúng thứ tự ngay cả khi mạng chậm, mỗi gói tối đa 1 giây.
  async function send() {
    if (!key || sending || controller.signal.aborted || (!stopped && count < rate / 5)) return;
    sending = true;
    const batch = [];
    let taken = 0;
    while (pending.length && taken < rate) {
      const chunk = pending[0];
      const room = rate - taken;
      if (chunk.length <= room) {
        batch.push(pending.shift());
        taken += chunk.length;
      } else {
        batch.push(chunk.subarray(0, room));
        pending[0] = chunk.subarray(room);
        taken += room;
      }
    }
    count -= taken;
    const pcm = encodeWav(batch, rate).slice(44);
    const final = stopped && count === 0;
    try {
      const response = await fetch(`${url}?rate=${rate}&final=${final}`, {
        method: "POST", headers: { "X-Recording": key }, body: pcm, signal: controller.signal,
      });
      if (!response.ok) return close();
      sending = false;
      if (!final) send();
    } catch {
      close();
    }
  }

  return {
    push(data) {
      if (stopped || controller.signal.aborted) return;
      pending.push(data);
      count += data.length;
      if (count >= rate / 5) send();
    },
    finish() {
      stopped = true;
      if (!controller.signal.aborted) {
        timer = setTimeout(() => close(), 8000);
        send();
      }
      return result;
    },
    close,
  };
}
