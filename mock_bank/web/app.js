/* The bank's web chat: shows a turn's events as they arrive and sends the client's answer to a card. */
// API_URL comes from /config.js, which the mock bank builds from API_PORT in .env.

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const log = $('log');
let sessionId = null;
let busy = false;

function addMsg(cls, text, extra) {
  const div = document.createElement('div');
  div.className = `msg ${cls}`;
  div.textContent = text;
  if (extra) {
    const src = document.createElement('span');
    src.className = 'src';
    src.textContent = extra;
    div.appendChild(src);
  }
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

function addCard(pendingId, card) {
  const div = document.createElement('div');
  div.className = 'card';
  const rows = Object.entries(card.rows || card)
    .filter(([k, v]) => typeof v !== 'object' && k !== 'action' && k !== 'ttl_sec')
    .map(([k, v]) => `<tr><td>${esc(k)}</td><td><b>${esc(v)}</b></td></tr>`).join('');
  div.innerHTML = `
    <h4>Please confirm</h4>
    <table>${rows}</table>
    <div class="ttl">expires in ${esc(card.ttl_sec || 120)} s · action: ${esc(card.action || '')}</div>
    <div class="btns">
      <button class="yes">Confirm</button>
      <button>Cancel</button>
    </div>`;
  const [yes, no] = div.querySelectorAll('button');
  const setDone = isDone => {
    [yes, no].forEach(b => b.disabled = isDone);
    div.classList.toggle('done', isDone);
  };
  const decide = async answer => {
    setDone(true);
    const r = await fetch(`${API_URL}/api/cards/${pendingId}/decision`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, answer }),
    });
    const data = await r.json();
    addMsg('bot', data.text || `outcome: ${data.outcome || data.detail || '?'}`);
    // After a failure the card is still open, and the client may press again.
    if (data.outcome === 'pending') setDone(false);
  };
  yes.onclick = () => decide('yes');
  no.onclick = () => decide('no');
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function openSession() {
  const user = $('user').value;
  let r;
  try {
    r = await fetch(`${API_URL}/api/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user }),
    });
  } catch (e) {
    addMsg('sys', `the session didn't open: ${e}`);
    return;
  }
  const data = await r.json();
  if (!r.ok) { addMsg('sys', `the session didn't open: ${data.detail}`); return; }
  sessionId = data.session_id;
  $('session-state').textContent = `session ${sessionId}`;
  $('session-sub').textContent = `${data.name} · ${data.role}`;
  $('text').disabled = false;
  $('send').disabled = false;
  $('tools').innerHTML = `<b>Visible tools (${(data.visible_tools || []).length})</b>` +
    (data.visible_tools || []).map(t => `<div class="t">${esc(t)}</div>`).join('');
  addMsg('sys', `session opened for ${data.name} (${data.role})`);
}

async function send(text) {
  addMsg('user', text);
  busy = true; $('send').disabled = true;
  try {
    const r = await fetch(`${API_URL}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });
    // For example, the api was restarted and has forgotten this page's session.
    if (!r.ok) { addMsg('sys', `the message wasn't accepted: ${(await r.json()).detail}`); return; }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const line = chunk.split('\n').find(l => l.startsWith('data: '));
        if (!line) continue;
        handleEvent(JSON.parse(line.slice(6)));
      }
    }
  } catch (e) {
    addMsg('sys', `network: ${e}`);
  } finally {
    busy = false; $('send').disabled = false;
  }
}

function handleEvent(ev) {
  if (ev.type === 'plan') addMsg('sys', `plan: ${ev.agents.join(' → ')}`);
  else if (ev.type === 'card') addCard(ev.pending_id, ev.card);
  else if (ev.type === 'reply') addMsg('bot', ev.text, ev.sources?.length ? `sources: ${ev.sources.join(', ')}` : null);
  else if (ev.type === 'error') addMsg('sys', `the turn failed: ${ev.detail}`);
}

$('form').onsubmit = e => {
  e.preventDefault();
  if (busy || !sessionId) return;
  const text = $('text').value.trim();
  if (!text) return;
  $('text').value = '';
  send(text);
};
$('user').onchange = () => { log.replaceChildren(); openSession(); };
if (sessionId === null) openSession();
