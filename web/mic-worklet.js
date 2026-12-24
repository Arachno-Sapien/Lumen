// Collects 512 samples (32 ms at 16 kHz) and hands them over as 16-bit PCM.
registerProcessor("mic", class extends AudioWorkletProcessor {
  constructor() { super(); this.block = new Int16Array(512); this.n = 0; }
  process([input]) {
    for (const s of input[0] ?? []) {
      this.block[this.n++] = Math.max(-1, Math.min(1, s)) * 32767;
      if (this.n === 512) { this.port.postMessage(this.block.slice()); this.n = 0; }
    }
    return true;
  }
});
