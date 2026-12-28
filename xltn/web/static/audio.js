// Ghi âm, đọc tệp và đóng gói WAV.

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

const worklet = URL.createObjectURL(new Blob([`
  registerProcessor("tap", class extends AudioWorkletProcessor {
    process([input]) { if (input[0]) this.port.postMessage(input[0].slice()); return true; }
  });`], { type: "text/javascript" }));

/**
 * Bắt đầu ghi từ micro, trả về hàm dừng cho ra tệp WAV.
 *
 * `clean`: nhờ trình duyệt lọc nhiễu và tăng âm. Có ích cho tiếng nói, nhưng xoá mất chính âm thanh
 * cần phân loại khi ghi tiếng động.
 */
export async function record({ clean }) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { noiseSuppression: clean, echoCancellation: false, autoGainControl: clean } });
  const context = new AudioContext(), chunks = [];
  try {
    await context.audioWorklet.addModule(worklet);
    const node = new AudioWorkletNode(context, "tap");
    node.port.onmessage = (event) => chunks.push(event.data);
    context.createMediaStreamSource(stream).connect(node);
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    throw error;
  }
  return () => {
    stream.getTracks().forEach((track) => track.stop());
    context.close();
    return encodeWav(chunks, context.sampleRate);
  };
}
