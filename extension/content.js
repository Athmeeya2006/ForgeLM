// Content script: guards the chat composer on ChatGPT, Claude and Gemini.
//
//  * paste   -> the clipboard text is redacted by the local firewall BEFORE it
//               lands in the composer (pastes are where .env files, logs and
//               customer records leak)
//  * send    -> Enter / the send button first scans the composer; if anything
//               is found the text is replaced and you review it (or it is sent
//               straight away when "review before send" is off)
//  * replies -> placeholders in the page ([NAME_1], ...) are shown with the
//               original values again, locally only (the provider never sees
//               them; the mapping lives in this tab and the firewall's memory)
//
// Fail closed: if the firewall is unreachable, pastes and sends are blocked
// (configurable in the popup).

(() => {
  const sessionId = crypto.randomUUID();
  let cfg = null;
  let mapping = {};
  let restoreRe = null;
  let cleanText = null; // composer text that already passed the scan
  let busy = false;

  const send = (msg) => new Promise((res) => chrome.runtime.sendMessage(msg, res));

  async function loadCfg() {
    cfg = await send({ type: "settings" });
  }
  loadCfg();
  chrome.storage.onChanged.addListener(loadCfg);

  // ---- composer helpers -------------------------------------------------
  function composerOf(node) {
    let el = node && node.nodeType === 1 ? node : node && node.parentElement;
    while (el) {
      if (el.tagName === "TEXTAREA") return el;
      if (el.getAttribute && el.getAttribute("contenteditable") === "true") {
        // climb to the outermost editable root
        while (el.parentElement && el.parentElement.isContentEditable) el = el.parentElement;
        return el;
      }
      el = el.parentElement;
    }
    return null;
  }

  function composer() {
    const active = composerOf(document.activeElement);
    if (active) return active;
    for (const sel of forgelmSite().composer) {
      const el = document.querySelector(sel);
      if (el) return composerOf(el) || el;
    }
    return null;
  }

  function sendButton() {
    for (const sel of forgelmSite().send) {
      const b = document.querySelector(sel);
      if (b && !b.disabled) return b;
    }
    return null;
  }

  const readText = (el) => (el.tagName === "TEXTAREA" ? el.value : el.innerText);

  function setTextarea(el, value) {
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set;
    setter.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
  }

  function writeText(el, text) {
    el.focus();
    if (el.tagName === "TEXTAREA") return setTextarea(el, text);
    document.execCommand("selectAll", false, null);
    document.execCommand("insertText", false, text);
  }

  function insertAtCursor(el, text) {
    el.focus();
    if (el.tagName === "TEXTAREA") {
      const { selectionStart: a, selectionEnd: b, value } = el;
      setTextarea(el, value.slice(0, a) + text + value.slice(b));
      el.selectionStart = el.selectionEnd = a + text.length;
      return;
    }
    document.execCommand("insertText", false, text);
  }

  // ---- toast -------------------------------------------------------------
  let toastEl = null;
  let toastTimer = null;
  function toast(kind, msg) {
    if (!toastEl) {
      toastEl = document.createElement("div");
      toastEl.className = "forgelm-toast";
      toastEl.setAttribute("role", "status");
      document.documentElement.appendChild(toastEl);
    }
    toastEl.dataset.kind = kind;
    toastEl.textContent = msg;
    toastEl.classList.add("forgelm-show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("forgelm-show"), kind === "error" ? 9000 : 5000);
  }

  function summary(counts) {
    const parts = Object.entries(counts || {}).map(([k, v]) => `${v} ${k}`);
    const n = Object.values(counts || {}).reduce((a, b) => a + b, 0);
    return { n, text: parts.join(", ") };
  }

  function learn(mp) {
    Object.assign(mapping, mp || {});
    const keys = Object.keys(mapping).filter((k) => typeof mapping[k] === "string");
    if (!keys.length) return;
    keys.sort((a, b) => b.length - a.length);
    const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    restoreRe = new RegExp(
      keys
        .map((k) => {
          let p = esc(k);
          if (/^[0-9A-Za-z]/.test(k)) p = "(?<![0-9A-Za-z])" + p;
          if (/[0-9A-Za-z]$/.test(k)) p = p + "(?![0-9A-Za-z])";
          return p;
        })
        .join("|"),
      "g"
    );
    scheduleRestore(document.body);
  }

  // ---- paste ---------------------------------------------------------------
  document.addEventListener(
    "paste",
    async (e) => {
      if (!cfg || !cfg.enabled) return;
      const el = composerOf(e.target);
      if (!el) return;
      const text = e.clipboardData && e.clipboardData.getData("text/plain");
      if (!text || !text.trim()) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      const res = await send({ type: "redact", text, sessionId });
      if (!res || !res.ok) {
        if (cfg.blockWhenOffline) {
          toast("error", `Paste blocked: privacy firewall unreachable (${(res && res.error) || "no reply"}). Start it, or turn off blocking in the extension.`);
          return;
        }
        insertAtCursor(el, text);
        toast("warn", "Firewall offline: pasted WITHOUT redaction.");
        return;
      }
      learn(res.mapping);
      insertAtCursor(el, res.redacted);
      const s = summary(res.counts);
      if (s.n) toast("ok", `Redacted ${s.n} item${s.n > 1 ? "s" : ""} on your machine (${s.text}).`);
    },
    true
  );

  // ---- send ---------------------------------------------------------------
  async function guardSend(e, proceed) {
    if (!cfg || !cfg.enabled) return;
    const el = composer();
    if (!el) return;
    const text = readText(el);
    if (!text.trim()) return;
    if (cleanText !== null && text === cleanText) return; // already scanned
    e.preventDefault();
    e.stopImmediatePropagation();
    if (busy) return;
    busy = true;
    try {
      const res = await send({ type: "redact", text, sessionId });
      if (!res || !res.ok) {
        if (cfg.blockWhenOffline) {
          toast("error", `Not sent: privacy firewall unreachable (${(res && res.error) || "no reply"}).`);
          return;
        }
        cleanText = text;
        toast("warn", "Firewall offline: sending WITHOUT redaction.");
        proceed();
        return;
      }
      learn(res.mapping);
      const s = summary(res.counts);
      if (!s.n || res.redacted === text) {
        cleanText = text;
        proceed();
        return;
      }
      writeText(el, res.redacted);
      cleanText = readText(el);
      if (cfg.reviewBeforeSend) {
        toast("ok", `Replaced ${s.n} item${s.n > 1 ? "s" : ""} (${s.text}). Review, then press Enter to send.`);
      } else {
        toast("ok", `Sent with ${s.n} item${s.n > 1 ? "s" : ""} redacted (${s.text}).`);
        proceed();
      }
    } finally {
      busy = false;
    }
  }

  function clickSend() {
    const b = sendButton();
    if (b) return b.click();
    const el = composer();
    if (el) el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true }));
  }

  document.addEventListener(
    "keydown",
    (e) => {
      if (e.key !== "Enter" || e.shiftKey || e.isComposing || e.altKey || e.ctrlKey || e.metaKey) return;
      if (!composerOf(e.target)) return;
      guardSend(e, clickSend);
    },
    true
  );

  document.addEventListener(
    "click",
    (e) => {
      const sel = forgelmSite().send.join(",");
      const b = e.target && e.target.closest && e.target.closest(sel);
      if (!b) return;
      guardSend(e, () => b.click());
    },
    true
  );

  // ---- restore placeholders in the page (local display only) -----------
  let pending = new Set();
  let scheduled = false;
  function scheduleRestore(node) {
    if (!node) return;
    pending.add(node);
    if (scheduled) return;
    scheduled = true;
    // a timer, not requestAnimationFrame: rAF is paused in background tabs,
    // and replies often stream in while the user is looking elsewhere
    setTimeout(() => {
      scheduled = false;
      const nodes = pending;
      pending = new Set();
      for (const n of nodes) restoreIn(n);
    }, 30);
  }

  function restoreText(node) {
    if (!restoreRe || !cfg || !cfg.restoreReplies) return;
    const v = node.nodeValue;
    if (!v || v.length < 3) return;
    const parent = node.parentElement;
    if (!parent || composerOf(parent)) return; // never touch what is being typed
    restoreRe.lastIndex = 0;
    if (!restoreRe.test(v)) return;
    restoreRe.lastIndex = 0;
    node.nodeValue = v.replace(restoreRe, (m) => mapping[m]);
    parent.classList.add("forgelm-restored");
    parent.title = "Shown with original values by ForgeLM (only on this device)";
  }

  function restoreIn(root) {
    if (root.nodeType === 3) return restoreText(root);
    if (root.nodeType !== 1) return;
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = w.nextNode())) restoreText(n);
  }

  new MutationObserver((muts) => {
    if (!restoreRe) return;
    for (const m of muts) {
      if (m.type === "characterData") scheduleRestore(m.target);
      for (const n of m.addedNodes) scheduleRestore(n);
    }
  }).observe(document.documentElement, { childList: true, subtree: true, characterData: true });
})();
