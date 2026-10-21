const KEYS = ["enabled", "blockWhenOffline", "reviewBeforeSend", "restoreReplies", "style", "profile", "firewallUrl"];

async function refreshHealth() {
  const h = await chrome.runtime.sendMessage({ type: "health" });
  const dot = document.getElementById("dot");
  const status = document.getElementById("status");
  if (h && h.ok) {
    dot.className = "dot up";
    status.textContent = `Firewall running (v${h.version || "?"}, policy ${h.policy ? h.policy.profile : "?"}).`;
    document.getElementById("engine").textContent = h.engine === "up" ? "SLM on" : "regex only";
  } else {
    dot.className = "dot down";
    status.textContent = "Firewall not reachable. Start it with: forge-firewall (or docker compose -f deploy/docker-compose.yml up in the ForgeLM repo)";
    document.getElementById("engine").textContent = "";
  }
}

async function init() {
  const s = await chrome.runtime.sendMessage({ type: "settings" });
  for (const k of KEYS) {
    const el = document.getElementById(k);
    if (el.type === "checkbox") el.checked = !!s[k];
    else el.value = s[k];
    el.addEventListener("change", async () => {
      const v = el.type === "checkbox" ? el.checked : el.value.trim();
      await chrome.storage.local.set({ [k]: v });
      if (k === "firewallUrl") refreshHealth();
    });
  }
  refreshHealth();
}

init();
