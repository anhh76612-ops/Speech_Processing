const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

const rate = 48000;
const tone = 200;
const input = Float32Array.from({ length: rate }, (_, i) => Math.sin(2 * Math.PI * tone * i / rate));

function shifted(ratio) {
  let Processor;
  runInNewContext(readFileSync(join(__dirname, "../xltn/web/static/pitch-worklet.js"), "utf8"), {
    AudioWorkletProcessor: class {}, sampleRate: rate,
    registerProcessor: (_, implementation) => { Processor = implementation; },
  });
  const processor = new Processor();
  const output = new Float32Array(input.length);
  for (let offset = 0; offset < input.length; offset += 128) {
    processor.process([[input.subarray(offset, offset + 128)]], [[output.subarray(offset, offset + 128)]], { ratio: [ratio] });
  }
  return output;
}

test("unity pitch plays the input directly", () => {
  assert.deepEqual(shifted(1), input);
});

test("pitch shifts both ways without changing the output length", () => {
  for (const ratio of [0.7, 1.4]) {
    const samples = shifted(ratio);
    assert.equal(samples.length, input.length);
    let peak = 0, dominant = 0;
    for (let frequency = 110; frequency <= 320; frequency += 2) {
      let real = 0, imaginary = 0;
      for (let i = rate / 4; i < rate; i += 8) {
        const phase = 2 * Math.PI * frequency * i / rate;
        real += samples[i] * Math.cos(phase);
        imaginary += samples[i] * Math.sin(phase);
      }
      const energy = Math.hypot(real, imaginary);
      if (energy > peak) [peak, dominant] = [energy, frequency];
    }
    assert.ok(Math.abs(dominant - tone * ratio) <= 12, `expected ${tone * ratio} Hz, heard ${dominant} Hz`);
  }
});
