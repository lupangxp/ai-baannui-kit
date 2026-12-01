const $ = id => document.getElementById(id);
let refs = [], loras = [];           // refs: [{blob, url}]
const MAX = 4;
function drawRefs() {
  $('refs').innerHTML = '';
  refs.forEach((r, i) => {
    const d = document.createElement('div'); d.className = 'ref';
    d.innerHTML = `<img src="${r.url}" alt="image ${i + 1}"><b>${i + 1}</b>`;
    const x = document.createElement('button'); x.textContent = '×'; x.onclick = () => { refs.splice(i, 1); drawRefs(); };
    d.appendChild(x); $('refs').appendChild(d);
  });
  $('refnote').textContent = refs.length ? `แนบ ${refs.length} รูป · ใน prompt เรียกว่า image 1${refs.length > 1 ? ' … image ' + refs.length : ''}` : 'ไม่แนบ = สร้างรูปใหม่ · แนบ 1 รูป = แก้รูป · แนบ 2–4 รูป = รวมรูป';
}
function addRef(blob) {
  if (refs.length >= MAX) { $('status').textContent = `แนบได้สูงสุด ${MAX} รูป`; return; }
  refs.push({ blob, url: URL.createObjectURL(blob) }); drawRefs();
}
$('attach').onclick = () => $('file').click();
$('file').onchange = e => { [...e.target.files].forEach(addRef); e.target.value = ''; };
document.addEventListener('paste', e => [...(e.clipboardData?.files || [])].filter(f => f.type.startsWith('image/')).forEach(addRef));
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => { e.preventDefault(); [...e.dataTransfer.files].filter(f => f.type.startsWith('image/')).forEach(addRef); });

fetch('/api/loras').then(r => r.json()).then(ls => {
  loras = ls;
  ls.forEach(l => { const o = document.createElement('option'); o.value = l.name; o.textContent = l.title + (l.edit ? ' (แก้รูป)' : ''); $('lora').appendChild(o); });
});
$('lora').onchange = () => {
  const l = loras.find(x => x.name === $('lora').value);
  $('lnote').textContent = l ? `${l.note} · trigger: ${l.trigger} · ${l.license}` : '';
  if (l && !l.edit && !$('p').value.includes(l.trigger)) $('p').value = l.trigger + ' ' + $('p').value;
  if (l && l.edit && !$('p').value.trim()) $('p').value = l.trigger;
};

async function go() {
  const prompt = $('p').value.trim();
  if (!prompt) { $('status').textContent = 'พิมพ์ prompt ก่อน'; return; }
  const [w, h] = $('size').value.split('x');
  const fd = new FormData();
  fd.append('prompt', prompt); fd.append('width', w); fd.append('height', h);
  if ($('seed').value !== '') fd.append('seed', $('seed').value);
  if ($('lora').value) fd.append('lora', $('lora').value);
  refs.forEach((r, i) => fd.append('images', r.blob, `ref${i + 1}.png`));
  const used = { prompt, refs: refs.length, lora: $('lora').value };
  $('go').disabled = true; $('bar').style.display = 'block'; $('bar').firstChild.style.width = '0';
  $('status').textContent = 'กำลังเริ่ม…';
  try {
    const r = await fetch('/api/generate', { method: 'POST', body: fd });
    if (!r.ok) { $('status').textContent = '✗ ' + ((await r.json()).detail || r.status); return; }
    const rd = r.body.getReader(), dec = new TextDecoder(); let buf = '';
    for (;;) {
      const { value, done } = await rd.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf('\n\n')) >= 0) {
        const line = buf.slice(0, i); buf = buf.slice(i + 2);
        if (!line.startsWith('data: ')) continue;
        const e = JSON.parse(line.slice(6));
        if (e.error) { $('status').textContent = '✗ ' + e.error; }
        else if (e.stage === 'opening') $('status').textContent = 'กำลังเปิดโมเดล (ครั้งแรกใช้เวลาหลายนาที)…';
        else if (e.stage === 'generating') { $('status').textContent = 'กำลังวาด…'; $('bar').firstChild.style.width = Math.round((e.progress || 0) * 100) + '%'; }
        else if (e.stage === 'done') { addCard(e, used); $('status').textContent = `เสร็จใน ${e.elapsed} วินาที`; }
      }
    }
  } catch (err) { $('status').textContent = '✗ ติดต่อหน้านี้ไม่ได้ ลองสั่ง ./start.sh ใหม่'; }
  finally { $('go').disabled = false; $('bar').style.display = 'none'; }
}
function addCard(e, u) {
  const c = document.createElement('div'); c.className = 'card';
  c.innerHTML = `<a href="${e.image}" target="_blank"><img src="${e.image}"></a><div class="meta">seed ${e.seed} · ${e.width}×${e.height} · รูปอ้างอิง ${u.refs}${u.lora ? ' · ' + u.lora : ''}</div>`;
  const row = document.createElement('div'); row.className = 'row';
  const use = document.createElement('button'); use.textContent = 'ใช้เป็นรูปอ้างอิง';
  use.onclick = async () => addRef(await (await fetch(e.image)).blob());
  const dl = document.createElement('a'); dl.href = e.image; dl.download = 'image.png'; dl.innerHTML = '<button>ดาวน์โหลด</button>';
  row.append(use, dl); c.appendChild(row); $('gal').prepend(c);
}
$('go').onclick = go;
