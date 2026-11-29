const log = document.getElementById("log"), q = document.getElementById("q"), sel = document.getElementById("model");
const send = document.getElementById("send"), speed = document.getElementById("speed");
const history = [];

// Light markdown for answers: text is escaped first, then **bold** and "- " / "1. " lines become simple HTML.
function md(text) {
  const esc = text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return esc.replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>").replace(/^(\s*)[*-] /gm, "$1• ").replace(/^#{1,4} (.*)$/gm, "<b>$1</b>");
}

function bubble(cls, text) {
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
  return d;
}

async function loadModels() {
  const r = await (await fetch("api/models")).json();
  if (r.error) bubble("bot err", r.error);
  sel.innerHTML = "";
  for (const m of r.models) {
    const o = document.createElement("option");
    o.value = m.id; o.textContent = m.title;
    sel.appendChild(o);
  }
  if (r.default) sel.value = r.default;
}

async function ask(text) {
  history.push({ role: "user", content: text });
  bubble("me", text);
  const out = bubble("bot", "");
  send.disabled = true;
  let answer = "";
  try {
    const r = await fetch("api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: sel.value, messages: history }) });
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!line.startsWith("data: ")) continue;
        const e = JSON.parse(line.slice(6));
        if (e.status) { out.textContent = e.status + "…"; out.classList.add("status"); }
        if (e.delta) { if (!answer) { out.textContent = ""; out.classList.remove("status"); } answer += e.delta; out.innerHTML = md(answer); }
        if (e.error) { out.textContent = e.error; out.classList.add("err"); }
        if (e.done && e.tok_s) speed.textContent = e.tok_s + " token/วิ";
        log.scrollTop = log.scrollHeight;
      }
    }
  } catch (err) {
    out.textContent = "เชื่อมต่อไม่ได้: " + err; out.classList.add("err");
  }
  if (answer) history.push({ role: "assistant", content: answer });
  else history.pop();      // no answer: drop the question so the next request does not carry two user turns
  send.disabled = false;
  q.focus();
}

document.getElementById("f").addEventListener("submit", e => {
  e.preventDefault();
  const t = q.value.trim();
  if (t && !send.disabled) { q.value = ""; ask(t); }
});
q.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); document.getElementById("f").requestSubmit(); } });
loadModels();
