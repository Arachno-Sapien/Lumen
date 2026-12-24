const MIC = 0x01, FRAME = 0x02, VOICE = 0x81;
const $ = (id) => document.getElementById(id);
function say(text, announce = true) {
  if ($("state").textContent === text) return;
  $("state").setAttribute("aria-live", announce ? "polite" : "off"); // a screen reader shouldn't talk over Lumen
  $("state").textContent = text;
}

// The conversation in text, for reading back or for anyone who can't hear the reply. Kept only while the page is open.
function show(who, text) {
  $("empty").hidden = true;
  let item = $("log").lastElementChild;
  if (item?.dataset.who !== who) {
    item = document.createElement("li");
    item.dataset.who = who;
    const name = document.createElement("b");
    name.textContent = who;
    item.append(name);
    $("log").append(item);
    if ($("log").children.length > 40) $("log").firstElementChild.remove();
  }
  item.append(` ${text}`);
  newest();
}
const newest = () => { $("chat").scrollTop = $("chat").scrollHeight; };
new ResizeObserver(newest).observe($("chat")); // the camera picture opening pushes the newest line out of view

let ws, mic, speaker, rate = 22050, nextAt = 0, playing = new Set(), camera, cameraTimer, retry = 1000;
let token = location.hash.slice(1);
if (token) history.replaceState(null, "", location.pathname); // the pairing token shouldn't stay in the address bar

function connect() {
  ws = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws");
  ws.binaryType = "arraybuffer";
  ws.onopen = () => ws.send(JSON.stringify({ type: "hello", token, device_key: localStorage.getItem("device_key") }));
  ws.onmessage = ({ data }) => (typeof data === "string" ? control(JSON.parse(data)) : play(data));
  ws.onclose = ({ code }) => {
    stopAudio();
    if (code === 4001) { say("This phone isn't paired. On the laptop, start Lumen with --pair and scan the code."); return; }
    if (code === 4000) { say("Another phone took over. Reload to use this one."); return; }
    say("Connection lost. Trying again.");
    setTimeout(connect, retry);
    retry = Math.min(retry * 2, 15000);
  };
}

function control(m) {
  if (m.type === "ready") {
    if (m.device_key) localStorage.setItem("device_key", m.device_key);
    token = ""; retry = 1000; say("Connected. Say hey Jarvis, or press Talk.");
    $("talk").textContent = "Talk";
    document.body.className = "live"; // a smaller button leaves room for the conversation
    $("where").textContent = m.online ? `Questions are answered online by ${m.online}.` : "Everything is worked out on your own laptop.";
  } else if (m.type === "state") {
    if (m.rate) rate = m.rate;
    say({ speaking: "Speaking", thinking: "Thinking" }[m.value] ?? "Listening", false);
  } else if (m.type === "said") show(m.who, m.text);
  else if (m.type === "stop_audio") stopAudio();
  else if (m.type === "frame_request") sendFrame();
  else if (m.type === "camera_off") closeCamera();
}

function play(buffer) {
  const bytes = new DataView(buffer);
  if (bytes.getUint8(0) !== VOICE) return;
  const n = (buffer.byteLength - 1) >> 1, audio = speaker.createBuffer(1, n, rate), out = audio.getChannelData(0);
  for (let i = 0; i < n; i++) out[i] = bytes.getInt16(1 + 2 * i, true) / 32768;
  const source = speaker.createBufferSource();
  source.buffer = audio;
  source.connect(speaker.destination);
  nextAt = Math.max(nextAt, speaker.currentTime + 0.1);
  source.start(nextAt);
  nextAt += audio.duration;
  playing.add(source);
  source.onended = () => playing.delete(source);
}

function stopAudio() {
  for (const s of playing) s.stop();
  playing.clear();
  nextAt = 0;
}

async function openCamera() {
  if (!camera) {
    camera = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } } });
    const view = $("view");
    view.srcObject = camera; view.hidden = false;
    const facing = camera.getVideoTracks()[0].getSettings().facingMode; // laptops usually don't say
    const faces_user = facing ? facing === "user" : !matchMedia("(pointer: coarse)").matches;
    ws.send(JSON.stringify({ type: "camera", faces_user }));
    await view.play();
    await new Promise((r) => setTimeout(r, 400)); // let the exposure settle
  }
  clearTimeout(cameraTimer);
  cameraTimer = setTimeout(closeCamera, 60000);
}

function closeCamera() {
  clearTimeout(cameraTimer);
  camera?.getTracks().forEach((t) => t.stop());
  camera = undefined;
  $("view").srcObject = null;
  $("view").hidden = true;
}

async function sendFrame() {
  try {
    say("Looking", false);
    await openCamera();
    const v = $("view"), k = Math.min(1, 640 / Math.max(v.videoWidth, v.videoHeight)), c = document.createElement("canvas");
    c.width = Math.round(v.videoWidth * k); c.height = Math.round(v.videoHeight * k);
    c.getContext("2d").drawImage(v, 0, 0, c.width, c.height);
    const jpeg = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.8));
    ws.send(new Blob([new Uint8Array([FRAME]), jpeg]));
  } catch {
    closeCamera();
    ws.send(JSON.stringify({ type: "camera_error" }));
  }
}

async function start() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
    mic = new AudioContext({ sampleRate: 16000 });
    speaker = new AudioContext();
    await Promise.all([mic.audioWorklet.addModule("mic-worklet.js"), mic.resume(), speaker.resume()]);
    const node = new AudioWorkletNode(mic, "mic");
    node.port.onmessage = ({ data }) => {
      if (ws?.readyState !== WebSocket.OPEN || ws.bufferedAmount > 64000) return; // drop rather than fall behind
      const out = new Uint8Array(1025);
      out[0] = MIC; out.set(new Uint8Array(data.buffer), 1);
      ws.send(out);
    };
    mic.createMediaStreamSource(stream).connect(node);
    navigator.wakeLock?.request("screen").catch(() => {});
    connect();
  } catch {
    say("I need the microphone. Allow it in your browser, then press Start again.");
    mic = undefined;
  }
}

$("talk").onclick = () => {
  if (!mic) { say("Connecting"); start(); }
  else if (ws?.readyState === WebSocket.OPEN) { ws.send(JSON.stringify({ type: "ptt" })); say("Go ahead", false); }
};
