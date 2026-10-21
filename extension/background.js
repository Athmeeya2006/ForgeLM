// Service worker: the only part of the extension that talks to the firewall.
// Content scripts cannot fetch http://127.0.0.1 from an https page (mixed
// content / private network rules); the service worker can, because the
// manifest grants host permission for localhost only. Text never goes
// anywhere else.

const DEFAULTS = {
  firewallUrl: "http://127.0.0.1:8080",
  enabled: true,
  blockWhenOffline: true,
  reviewBeforeSend: true,
  restoreReplies: true,
  style: "placeholder",
  profile: "standard",
};

// /redact accepts up to 32 KB; bigger pastes are split on line boundaries
// and redacted piecewise with the same session, so numbering stays consistent.
const MAX_PIECE = 30 * 1024;

async function settings() {
  const s = await chrome.storage.local.get(DEFAULTS);
  return { ...DEFAULTS, ...s };
}

function pieces(text) {
  const enc = new TextEncoder();
  if (enc.encode(text).length <= MAX_PIECE) return [text];
  const out = [];
  let cur = "";
  for (const line of text.split(/(?<=\n)/)) {
    if (enc.encode(cur + line).length > MAX_PIECE && cur) {
      out.push(cur);
      cur = "";
    }
    if (enc.encode(line).length > MAX_PIECE) {
      for (let i = 0; i < line.length; i += MAX_PIECE / 4) out.push(line.slice(i, i + MAX_PIECE / 4));
    } else {
      cur += line;
    }
  }
  if (cur) out.push(cur);
  return out;
}

async function redact(text, sessionId) {
  const s = await settings();
  const base = s.firewallUrl.replace(/\/+$/, "");
  let redacted = "";
  const counts = {};
  let mapping = {};
  let engine = "none";
  for (const piece of pieces(text)) {
    if (!piece.trim()) {
      redacted += piece;
      continue;
    }
    const r = await fetch(`${base}/redact`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        text: piece,
        session_id: sessionId,
        style: s.style,
        policy: { profile: s.profile },
      }),
    });
    if (!r.ok) {
      let msg = `firewall returned ${r.status}`;
      try {
        msg = (await r.json()).error.message || msg;
      } catch (_) {}
      throw new Error(msg);
    }
    const body = await r.json();
    redacted += body.redacted_text;
    for (const [k, v] of Object.entries(body.counts || {})) counts[k] = (counts[k] || 0) + v;
    mapping = body.mapping || mapping;
    engine = body.engine;
  }
  return { redacted, counts, mapping, engine };
}

async function health() {
  const s = await settings();
  try {
    const r = await fetch(s.firewallUrl.replace(/\/+$/, "") + "/health", { cache: "no-store" });
    if (!r.ok) return { ok: false };
    return { ok: true, ...(await r.json()) };
  } catch (e) {
    return { ok: false, error: String(e) };
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, reply) => {
  (async () => {
    try {
      if (msg.type === "redact") reply({ ok: true, ...(await redact(msg.text, msg.sessionId)) });
      else if (msg.type === "health") reply(await health());
      else if (msg.type === "settings") reply(await settings());
      else reply({ ok: false, error: "unknown message" });
    } catch (e) {
      reply({ ok: false, error: String(e && e.message ? e.message : e) });
    }
  })();
  return true; // async reply
});
