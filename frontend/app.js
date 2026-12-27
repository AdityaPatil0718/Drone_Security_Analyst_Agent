const $ = (id) => document.getElementById(id);
const newId = () => crypto.randomUUID?.() ?? '10000000-1000-4000-8000-100000000000'.replace(/[018]/g,
  (c) => (c ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (c / 4)))).toString(16));

// Session state survives page reloads; chat memory lives on the server.
let sessionId = localStorage.sessionId || (localStorage.sessionId = newId());
let mediaId = localStorage.mediaId || null;
let apiKey = localStorage.apiKey || '';
let busy = false; // a question is waiting for its answer

async function api(path, options = {}) {
  const res = await fetch('/api/v1' + path, { ...options, headers: { ...options.headers, 'X-API-Key': apiKey } });
  if (res.status === 401 && (apiKey = prompt('API key') || '')) {
    localStorage.apiKey = apiKey;
    return api(path, options);
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const message = typeof data.detail === 'string' ? data.detail : 'Request failed';
    throw Object.assign(new Error(message), { status: res.status });
  }
  return data;
}
const post = (path, body) => api(path, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});

function addMessage(who, text, frames = []) {
  const div = document.createElement('div');
  div.className = 'msg ' + who;
  div.textContent = text;
  if (frames.length) {
    const times = div.appendChild(document.createElement('div'));
    times.className = 'times';
    for (const { timestamp_seconds: s } of frames) {
      const b = times.appendChild(document.createElement('button'));
      b.textContent = `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
      b.onclick = () => { $('video').currentTime = s; $('video').play(); };
    }
  }
  $('log').append(div);
  $('log').scrollTop = $('log').scrollHeight;
  return div;
}

const setReady = (ready) => { $('query').disabled = $('send').disabled = !ready || busy; };
let ready = false;
const showVideo = (id) => { $('video').src = `/api/v1/media/${id}/file?api_key=${encodeURIComponent(apiKey)}`; };

async function watch(id) {
  setReady(ready = false);
  showVideo(id);
  while (id === mediaId) {
    try {
      const s = await api(`/media/${id}/status`);
      if (id !== mediaId) return;
      if (s.processing_status === 'completed') {
        $('status').textContent = 'Ready. Ask a question.';
        showVideo(id);
        return setReady(ready = true);
      }
      if (s.processing_status === 'failed') {
        $('status').textContent = `Processing failed: ${s.error_message}`;
        return setReady(ready = false);
      }
      setReady(ready = s.ready_to_answer); // no need to wait for the whole video
      $('status').textContent = ready
        ? 'You can ask now. Still analysing the rest of the video.'
        : `Analysing: ${s.processing_stage || 'waiting'}`;
    } catch (e) {
      $('status').textContent = e.message;
      if (e.status === 404) return;
    }
    await new Promise((r) => setTimeout(r, 2000));
  }
}

async function loadHistory() {
  $('log').replaceChildren();
  if (!mediaId) return;
  try {
    const items = await post('/chat/history', { session_id: sessionId, media_id: mediaId });
    for (const i of items) {
      addMessage('user', i.user_query);
      addMessage('bot', i.assistant_response, i.sources);
    }
    $('download').disabled = !items.length;
  } catch (e) { addMessage('bot', e.message); }
}

$('file').onchange = async () => {
  const file = $('file').files[0];
  if (!file) return;
  const body = new FormData();
  body.append('file', file);
  setReady(false);
  $('status').textContent = 'Uploading…';
  try {
    const media = await api('/media/upload', { method: 'POST', body });
    mediaId = localStorage.mediaId = media.id;
    $('log').replaceChildren();
    $('download').disabled = true;
    watch(mediaId);
  } catch (e) { $('status').textContent = e.message; }
};

$('form').onsubmit = async (event) => {
  event.preventDefault();
  const query = $('query').value.trim();
  if (!query || busy) return;
  const asked = mediaId;
  $('query').value = '';
  addMessage('user', query);
  const pending = addMessage('bot', 'Thinking…');
  busy = true;
  setReady(ready);
  try {
    const r = await post('/chat/query', { session_id: sessionId, media_id: asked, query });
    pending.remove();
    if (asked === mediaId) {
      addMessage('bot', r.answer, r.relevant_frames);
      $('download').disabled = false;
    }
  } catch (e) { pending.textContent = e.message; }
  busy = false;
  setReady(ready);
};

$('reset').onclick = () => {
  sessionId = localStorage.sessionId = newId();
  $('log').replaceChildren();
  $('download').disabled = true;
};

// Every question of this chat, with its answer and what was retrieved for it.
$('download').onclick = async () => {
  try {
    const turns = await post('/chat/history', { session_id: sessionId, media_id: mediaId });
    const data = { media_id: mediaId, session_id: sessionId, exported_at: new Date().toISOString(), turns };
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
    link.download = `retrieval-${mediaId}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  } catch (e) { $('status').textContent = e.message; }
};

if (mediaId) { loadHistory(); watch(mediaId); }
