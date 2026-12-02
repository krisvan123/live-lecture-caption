// Browser side: shows captions pushed by the server over a WebSocket.
const $ = (id) => document.getElementById(id);
const LABELS = { loopback: "Loopback (audio laptop)", mic: "Mikrofon", file: "File demo" };
let running = false;
let ws;

function fmt(sec) { return sec == null ? "–" : `${sec.toFixed(2)} s`; }
function ts(start) {
  const m = Math.floor(start / 60), s = Math.floor(start % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
function scroll() { if ($("autoscroll").checked) $("captions").scrollTop = $("captions").scrollHeight; }

function addFinal(ev) {
  $("empty").hidden = true;
  const p = document.createElement("p");
  p.className = "line";
  p.innerHTML = `<span class="ts">${ts(ev.start)}</span>`;
  p.append(document.createTextNode(ev.text));
  $("finals").append(p);
  $("partial").textContent = "";
  scroll();
}

function setRunning(on, source) {
  running = on;
  $("dot").classList.toggle("on", on);
  $("toggle").textContent = on ? "Stop" : "Start";
  $("toggle").classList.toggle("stop", on);
  $("status").textContent = on ? "Listening" : "Idle";
  $("source").disabled = $("sample").disabled = on;
  if (on && source) msg(source);
}

function msg(text, err = false) { $("msg").textContent = text || ""; $("msg").classList.toggle("err", err); }

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    switch (ev.type) {
      case "hello":
        $("model").textContent = ev.model;
        $("source").innerHTML = ev.sources.map((s) => `<option value="${s}">${LABELS[s] || s}</option>`).join("");
        $("sample").innerHTML = ev.samples.map((s) => `<option>${s}</option>`).join("");
        $("sample").hidden = $("source").value !== "file";
        $("toggle").disabled = ev.sources.length === 0;
        if (!ev.sources.length) msg("Tidak ada sumber audio terdeteksi.", true);
        $("finals").innerHTML = "";
        ev.finals.forEach(addFinal);
        setRunning(ev.running);
        break;
      case "status":
        setRunning(ev.running, ev.source);
        if (ev.error) msg("Error: " + ev.error, true);
        else if (ev.saved) msg("Tersimpan: " + ev.saved);
        break;
      case "partial":
        $("partial").textContent = ev.text;
        if (ev.text) $("empty").hidden = true;
        scroll();
        break;
      case "final":
        if (ev.text) addFinal(ev); else $("partial").textContent = "";
        break;
      case "stats":
        $("lat").textContent = fmt(ev.partial_latency_last);
        $("latAvg").textContent = fmt(ev.partial_latency_avg);
        $("latFinal").textContent = fmt(ev.final_latency_avg);
        $("rtf").textContent = ev.rtf == null ? "–" : ev.rtf.toFixed(2);
        break;
    }
  };
  ws.onclose = () => { setRunning(false); msg("Koneksi terputus, mencoba lagi…", true); setTimeout(connect, 1500); };
}

$("toggle").onclick = () => {
  if (running) return ws.send(JSON.stringify({ action: "stop" }));
  $("finals").innerHTML = ""; $("partial").textContent = ""; msg("");
  ws.send(JSON.stringify({ action: "start", source: $("source").value, sample: $("sample").value }));
};
$("source").onchange = () => { $("sample").hidden = $("source").value !== "file"; };
let size = 26;
const setSize = (d) => { size = Math.min(48, Math.max(16, size + d)); document.documentElement.style.setProperty("--caption", size + "px"); };
$("bigger").onclick = () => setSize(2);
$("smaller").onclick = () => setSize(-2);
$("copy").onclick = async () => {
  const text = [...document.querySelectorAll("#finals .line")].map((p) => p.textContent).join("\n");
  try { await navigator.clipboard.writeText(text); msg("Transkrip disalin."); } catch { msg("Gagal menyalin.", true); }
};

connect();
