const $ = (id) => document.getElementById(id);
const make = (tag, text, props = {}) => Object.assign(document.createElement(tag), text === undefined ? {} : { textContent: text }, props);

let token = location.hash.slice(1) || sessionStorage.getItem("token");
if (location.hash) history.replaceState(null, "", location.pathname);
if (token) sessionStorage.setItem("token", token);

let ws, now = {}, state = "starting", closed = false, countdown;
const drawn = {}; // what each part was last drawn from, so a refresh doesn't disturb focus or typing
function send(action, fields = {}) {
  $("problem").hidden = true;
  if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ do: action, ...fields }));
}

function connect() {
  ws = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws");
  ws.onopen = () => ws.send(JSON.stringify({ token }));
  ws.onmessage = ({ data }) => { const m = JSON.parse(data); on[m.type]?.(m); };
  ws.onclose = ({ code }) => {
    if (closed) return;
    if (code === 4001) return setState("failed", "Open Lumen from its icon.");
    // Don't reconnect: once Lumen has stopped, something else could answer at this address.
    sessionStorage.removeItem("token");
    setState("failed", "Lumen isn't running. Close this window and open Lumen from its icon.");
  };
}

const NAMES = { starting: "Starting", listening: "Listening", thinking: "Thinking", speaking: "Speaking", failed: "Lumen stopped", closed: "Closed" };
function setState(value, detail = "") {
  state = value;
  const phone = now.phone?.connected, off = value === "listening" && now.muted && !phone;
  document.body.dataset.state = off ? "off" : value;
  const text = off ? "Microphone off" : NAMES[value] ?? value;
  // A screen reader hears problems and the start, but isn't made to talk over every reply.
  $("state").setAttribute("aria-live", ["thinking", "speaking"].includes(value) || (value === "listening" && drawn.ready) ? "off" : "polite");
  if ($("state").textContent !== text) $("state").textContent = text;
  if (value === "listening") drawn.ready = true;
  $("hint").textContent = detail || (off ? now.mic_problem || "Lumen can't hear you. You can still type." :
    value !== "listening" ? "" : phone ? "Using your phone's microphone and camera." :
    now.settings?.hey_lumen ? 'Say "hey Lumen", or press the lamp.' : now.settings?.wake_word ? 'Say "hey Jarvis", or press the lamp.' : "Press the lamp, then speak.");
  $("stop").hidden = !["thinking", "speaking"].includes(value);
  $("lamp").disabled = ["starting", "failed", "closed"].includes(value);
}

function said({ who, text }) {
  $("empty").hidden = true;
  let item = $("log").lastElementChild;
  if (item?.dataset.who !== who) {
    item = make("li");
    item.dataset.who = who;
    item.append(make("b", who));
    $("log").append(item);
    if ($("log").children.length > 60) $("log").firstElementChild.remove();
  }
  item.append(` ${text}`);
  $("chat").scrollTop = $("chat").scrollHeight;
}
new ResizeObserver(() => { $("chat").scrollTop = $("chat").scrollHeight; }).observe($("chat"));

function picture({ jpeg, box }) {
  $("photo").src = `data:image/jpeg;base64,${jpeg}`;
  $("photo").alt = box ? `The last picture Lumen looked at, with the ${box.name} outlined` : "The last picture Lumen looked at";
  $("box").hidden = !box;
  if (box) {
    for (const [side, v] of Object.entries({ left: box.x, top: box.y, width: box.w, height: box.h })) $("box").style[side] = `${v * 100}%`;
    $("box").className = box.y < 0.12 ? "low" : "";
    $("box").firstChild.textContent = box.name;
  }
  $("seen").hidden = false;
}

const day = (iso) => {
  const d = new Date(iso), days = Math.round((new Date(d).setHours(0, 0, 0, 0) - new Date().setHours(0, 0, 0, 0)) / 864e5);
  const name = { "-1": "Yesterday", 0: "Today", 1: "Tomorrow" }[days] ?? d.toLocaleDateString([], { weekday: "long", day: "numeric", month: "long" });
  return `${name}, ${d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
};

function list(id, items, none, row) {
  const key = JSON.stringify(items);
  if (drawn[id] === key) return;
  drawn[id] = key;
  $(id).replaceChildren(...(items.length ? items.map((item) => {
    const { text, small, remove, sure } = row(item), li = make("li"), words = make("span", text);
    if (small) words.append(Object.assign(make("small", small), { ends: item.at && /^\d+ (hour|minute|second).* timer/.test(text) ? item.at : null }));
    const button = make("button", "Delete", { type: "button", className: "plain" });
    button.setAttribute("aria-label", `Delete ${text}`);
    button.onclick = () => ask(sure, text, "Delete", remove);
    li.append(words, button);
    return li;
  }) : [make("li", none, { className: "none" })]));
}

function ask(title, text, yes, then) {
  const box = $("sure"), [heading, body] = [box.querySelector("h2"), box.querySelector("p")];
  heading.textContent = title; body.textContent = text;
  box.querySelector(".danger").textContent = yes;
  box.returnValue = "no";
  box.onclose = () => { if (box.returnValue === "yes") then(); };
  box.showModal();
}

// Timers count down in the list. Everything else shows its time of day.
setInterval(() => {
  for (const s of document.querySelectorAll("#reminders small")) {
    if (!s.ends) continue;
    const left = Math.max(0, Math.round((new Date(s.ends) - Date.now()) / 1000));
    s.textContent = left ? `${left >= 60 ? `${Math.floor(left / 60)} min ` : ""}${left % 60} s left` : "Done";
  }
}, 500);

const gb = (mb) => `${(mb / 1024).toFixed(1)} GB`;
const speed = (s, goal) => (s ? `About ${(s.ms / 1000).toFixed(1)} seconds. ${s.ms <= goal ? "That's within" : "That's slower than"} the ${goal / 1000} second goal. Based on your last ${s.n} question${s.n > 1 ? "s" : ""}.` : "Not measured yet. Ask something first.");

function status(m) {
  now = m;
  setState(state, state === "listening" ? "" : $("hint").textContent);
  const { settings, phone, health, online } = m;
  $("mic").hidden = phone.connected;
  $("mic").textContent = m.muted ? "Turn microphone on" : "Turn microphone off";
  const where = online ? `Questions are answered online by ${online}. Pictures and notes stay here unless you allowed them.` : "Everything is worked out on this laptop.";
  $("where").textContent = where;

  list("notes", m.notes, "No notes yet. You can also say: remember that my locker is number 14.",
    (n) => ({ text: n.text, small: day(n.at), sure: "Delete this note?", remove: () => send("delete_note", { id: n.id }) }));
  list("reminders", m.reminders, "No reminders set. You can also say: remind me to call Ali at five.",
    (r) => ({ text: r.text, small: day(r.at), sure: "Delete this reminder?", remove: () => send("delete_reminder", { id: r.id }) }));
  list("objects", m.objects, "Nothing taught yet.",
    (name) => ({ text: name, sure: "Forget what this looks like?", remove: () => send("delete_object", { name }) }));

  $("phone-state").textContent = phone.connected ? "Your phone is connected. Lumen is using its microphone, speaker and camera." :
    phone.address && phone.paired ? `Ready. On your phone, open ${phone.address} and press Start.` :
    phone.address ? "Tailscale is connected. Now pair your phone." : "Your phone can be Lumen's microphone, speaker and camera, at home or away.";
  $("tailscale").disabled = !!phone.address;
  $("tailscale").textContent = phone.address ? "Connected" : "Connect with Tailscale";
  if (phone.address) $("approve").hidden = true;
  $("pair").disabled = !phone.address;
  $("unpair").hidden = !phone.paired;
  if (phone.connected) hideCode();

  for (const input of document.querySelectorAll("#settings [data-key]")) {
    const value = settings[input.dataset.key];
    if (input === document.activeElement && input.type === "range") continue;
    if (input.type === "checkbox") input.checked = value;
    else if (input.type === "radio") input.checked = input.value === value;
    else { input.value = value; shown(input); }
  }

  const model = { ready: "Ready", waiting: "Running. It loads when you ask something.", stopped: "Stopped. Lumen can't answer most questions." }[m.ollama];
  if (drawn.model !== m.ollama) {
    drawn.model = m.ollama;
    $("h-model").replaceChildren(model);
    if (m.ollama === "stopped") $("h-model").append(make("br"), make("button", "Start it", { type: "button", onclick: (e) => { e.target.disabled = true; e.target.textContent = "Starting"; send("start_ollama"); } }));
  }
  $("h-where").textContent = where;
  $("h-talk").textContent = speed(health.speeds.talk, 1500);
  $("h-look").textContent = speed(health.speeds.look, 4000);
  $("h-vram").textContent = health.vram_mb === null ? "No NVIDIA graphics card found." : `${gb(health.vram_mb)}, including other apps. Lumen aims to stay under 3.6 GB.`;
  $("h-ram").textContent = `${gb(health.ram_mb)}. Lumen aims to stay under 6 GB.`;
  $("h-power").textContent = !health.battery ? "Plugged in." : health.battery.plugged ? `Plugged in, battery at ${health.battery.percent}%.` : `On battery, ${health.battery.percent}% left. Lumen is saving power.`;
}

function problem(text) {
  $("problem").querySelector("p").textContent = text;
  $("problem").hidden = false;
}

function hideCode() { clearInterval(countdown); $("code").hidden = true; }

const on = {
  hello(m) {
    $("log").replaceChildren();
    m.said.forEach(said);
    if (m.picture) picture(m.picture);
    if (!drawn.voices) {
      drawn.voices = true;
      for (const v of m.voices) {
        const label = make("label", undefined, { className: "check" }), input = make("input", undefined, { type: "radio", name: "voice", value: v.id });
        input.dataset.key = "voice";
        label.append(input, make("span", v.name));
        $("voices").append(label);
      }
    }
    setState(m.state, m.detail);
  },
  state: (m) => {
    setState(m.value, m.detail);
    if (m.value === "closed") { closed = true; window.close(); }
  },
  said, picture, status,
  problem: (m) => problem(m.text),
  link(m) {
    $("approve").querySelector("span").textContent = m.text;
    $("approve").querySelector("a").href = m.url;
    $("approve").hidden = false;
  },
  pairing(m) {
    $("code").querySelector("img").src = m.qr;
    $("code").hidden = false;
    clearInterval(countdown);
    const until = Date.now() + m.seconds * 1000;
    const tick = () => {
      const s = Math.round((until - Date.now()) / 1000);
      if (s <= 0) return hideCode();
      $("left").textContent = `Works for ${s >= 60 ? `${Math.floor(s / 60)} min ` : ""}${s % 60} s, for one phone.`;
    };
    tick();
    countdown = setInterval(tick, 1000);
  },
};

function shown(input) {
  const unit = { pause: `${(input.value / 1000).toFixed(1)} seconds`, fov: `${input.value} degrees` }[input.id];
  document.querySelector(`output[for="${input.id}"]`).textContent = unit ?? `${input.value}%`;
}
function open(page) {
  $("problem").hidden = true;
  for (const s of document.querySelectorAll("main > section")) s.hidden = s.id !== page;
  for (const b of document.querySelectorAll("nav button")) b.toggleAttribute("aria-current", b.dataset.page === page);
  document.querySelector(`nav [data-page="${page}"]`).setAttribute("aria-current", "page");
}

document.querySelector("nav").onclick = (e) => { if (e.target.dataset.page) open(e.target.dataset.page); };
$("problem").querySelector("button").onclick = () => { $("problem").hidden = true; };
$("lamp").onclick = () => { send("talk"); $("hint").textContent = "Go ahead, I'm listening."; };
$("stop").onclick = () => send("stop");
$("mic").onclick = () => send("mic", { on: !!now.muted });
$("camera-off").onclick = () => send("camera_off");
$("tries").onclick = (e) => { if (e.target.type === "button") send("ask", { text: e.target.textContent }); };
$("ask").onsubmit = (e) => { e.preventDefault(); if ($("lamp").disabled) return problem("Lumen is still starting. Try again in a moment."); if ($("words").value.trim()) send("ask", { text: $("words").value }); $("words").value = ""; };
$("add-note").onsubmit = (e) => { e.preventDefault(); send("add_note", { text: $("note").value }); e.target.reset(); };
$("add-reminder").onsubmit = (e) => {
  e.preventDefault();
  if (new Date($("when").value) <= new Date()) return problem("That time has already passed. Pick a later one.");
  send("add_reminder", { text: $("what").value, at: $("when").value });
  $("what").value = "";
};
$("teach").onsubmit = (e) => { e.preventDefault(); send("ask", { text: `This is my ${$("thing").value}` }); e.target.reset(); open("talk"); };
$("wipe").onclick = () => ask("Forget everything?", "This deletes all your notes, reminders and taught things for good.", "Forget everything", () => send("wipe"));
$("tailscale").onclick = () => { $("tailscale").disabled = true; $("tailscale").textContent = "Connecting"; send("tailscale"); };
$("pair").onclick = () => send("pair");
$("unpair").onclick = () => ask("Forget all paired phones?", "They are disconnected, and each needs a new pairing code.", "Forget phones", () => send("unpair"));
$("quit").onclick = () => send("quit");
$("settings").oninput = (e) => { if (e.target.type === "range") shown(e.target); };
$("settings").onchange = ({ target: t }) => {
  if (t.dataset.key) send("set", { key: t.dataset.key, value: t.type === "checkbox" ? t.checked : t.type === "range" ? Number(t.value) : t.value });
};

connect();
