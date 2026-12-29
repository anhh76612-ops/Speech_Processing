class PitchShift extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [{ name: "ratio", defaultValue: 1, minValue: 0.5, maxValue: 2, automationRate: "k-rate" }];
  }

  constructor() {
    super();
    this.window = Math.round(sampleRate * 0.05);
    this.buffers = [];
    this.write = 0;
    this.phase = 0;
    this.mix = 0;
  }

  process([input], [output], { ratio: [pitch] }) {
    if (!input.length) return true;
    const size = this.window + 2;
    while (this.buffers.length < input.length) this.buffers.push(new Float32Array(size));
    const step = (1 - pitch) / this.window;
    const wet = Math.abs(pitch - 1) > 0.001 ? 1 : 0;

    // Hai đầu đọc trượt lệch nửa chu kỳ, mỗi đầu nhường âm lượng trước khi quay về đầu cửa sổ.
    for (let i = 0; i < output[0].length; i++) {
      const other = (this.phase + 0.5) % 1;
      const a = (this.write + size - this.phase * this.window) % size;
      const b = (this.write + size - other * this.window) % size;
      const gain = 0.5 - 0.5 * Math.cos(2 * Math.PI * this.phase);
      this.mix += (wet - this.mix) / (sampleRate * 0.005);

      for (let channel = 0; channel < input.length; channel++) {
        const buffer = this.buffers[channel];
        const dry = buffer[this.write] = input[channel][i];
        const shifted = gain * read(buffer, a) + (1 - gain) * read(buffer, b);
        output[channel][i] = dry + this.mix * (shifted - dry);
      }

      this.write = (this.write + 1) % size;
      this.phase += step;
      this.phase -= Math.floor(this.phase);
    }
    return true;
  }
}

function read(buffer, position) {
  const i = Math.floor(position);
  return buffer[i] + (position - i) * (buffer[(i + 1) % buffer.length] - buffer[i]);
}

registerProcessor("pitch-shift", PitchShift);
