// Runs the real background.js against a live firewall (default :8000).
//   node extension/test/background.test.mjs [http://127.0.0.1:8000]
import { readFileSync } from "node:fs";
import vm from "node:vm";

const url = process.argv[2] || "http://127.0.0.1:8000";
let listener = null;
const store = { firewallUrl: url };
const chrome = {
  storage: { local: { get: async (d) => ({ ...d, ...store }) } },
  runtime: { onMessage: { addListener: (fn) => (listener = fn) } },
};
vm.runInNewContext(readFileSync(new URL("../background.js", import.meta.url), "utf8"),
  { chrome, fetch, TextEncoder, console });
const ask = (msg) => new Promise((res) => listener(msg, {}, res));
let fails = 0;
const check = (name, ok, got) => { console.log((ok ? "PASS " : "FAIL ") + name + (ok ? "" : "  got: " + JSON.stringify(got))); if (!ok) fails++; };

const h = await ask({ type: "health" });
check("health reaches the firewall", h.ok && h.status === "ok", h);

const sid = "test-" + Date.now();
const a = await ask({ type: "redact", text: "mail priya@x.com", sessionId: sid });
const b = await ask({ type: "redact", text: "cc bob@y.org and priya@x.com", sessionId: sid });
check("redacts via the firewall", a.ok && a.redacted === "mail [EMAIL_1]", a);
check("session keeps numbering across pastes", b.redacted === "cc [EMAIL_2] and [EMAIL_1]", b);
check("mapping accumulates for restore", b.mapping["[EMAIL_1]"] === "priya@x.com" && b.mapping["[EMAIL_2]"] === "bob@y.org", b.mapping);

const big = ("line with priya@x.com in it\n").repeat(2500);   // ~70 KB > 32 KB limit
const c = await ask({ type: "redact", text: big, sessionId: sid });
check("large paste is split under the 32 KB limit and fully redacted",
  c.ok && !c.redacted.includes("priya@x.com") && c.redacted.split("\n").length === big.split("\n").length, c.error || c.redacted.slice(0, 80));

store.firewallUrl = "http://127.0.0.1:9";
const d = await ask({ type: "redact", text: "mail priya@x.com", sessionId: sid });
check("unreachable firewall reports an error (content script then fails closed)", d.ok === false && !!d.error, d);
process.exit(fails ? 1 : 0);
