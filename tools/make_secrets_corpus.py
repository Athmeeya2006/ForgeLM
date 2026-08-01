"""Generate the seeded Tier 1 secrets corpus (V2 Gate V2-1).

Plants format-valid (synthetic) secrets of every Tier 1 type into realistic
carrier text, interleaved with decoys (git shas, uuids, normal prose) that must
NOT be flagged, so the corpus measures both recall (every planted secret found)
and precision (few false positives). Writes:
  proxy/tests/data/secrets_corpus.txt   - the text
  proxy/tests/data/secrets_truth.json   - [{start,end,type,value}]
Deterministic (seeded), committed, and re-runnable.
"""

from __future__ import annotations

import base64
import json
import os
import random

R = random.Random(20260703)
A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
a = "abcdefghijklmnopqrstuvwxyz"
D = "0123456789"
HEX = "0123456789abcdef"
B64 = A + a + D + "+/"
B64U = A + a + D + "-_"


def rs(alpha, n):
    return "".join(R.choice(alpha) for _ in range(n))


def jwt():
    hdr = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    pay = base64.urlsafe_b64encode(b'{"sub":"1234567890","name":"x"}').decode().rstrip("=")
    return f"{hdr}.{pay}.{rs(B64U, 43)}"


def pem():
    body = "\n".join(rs(B64, 64) for _ in range(4))
    return "-----BEGIN RSA PRIVATE KEY-----\n" + body + "\n-----END RSA PRIVATE KEY-----"


# each returns a format-valid synthetic secret string
GENERATORS = {
    "API_KEY": [
        lambda: "AKIA" + rs(A + D, 16),
        lambda: "AIza" + rs(B64U, 35),
        lambda: "sk-" + rs(A + a + D, 32),
        lambda: "sk-ant-api03-" + rs(B64U, 40),
        lambda: "sk-proj-" + rs(B64U, 40),
        lambda: "sk_live_" + rs(A + a + D, 24),
        lambda: "ghp_" + rs(A + a + D, 36),
        lambda: "xoxb-" + rs(D, 12) + "-" + rs(A + a + D, 24),
        lambda: "hf_" + rs(A + a + D, 34),
        lambda: "SG." + rs(B64U, 22) + "." + rs(B64U, 43),
    ],
    "JWT": [jwt],
    "PRIVATE_KEY": [pem],
    "WEBHOOK": [
        lambda: "https://hooks.slack.com/services/T" + rs(A + D, 8) + "/B"
                + rs(A + D, 8) + "/" + rs(A + a + D, 24),
        lambda: "https://discord.com/api/webhooks/" + rs(D, 18) + "/" + rs(B64U, 60),
    ],
    "CONN_STRING": [
        lambda: "postgres://admin:" + rs(A + a + D, 12) + "@db.example.com:5432/app",
        lambda: "mongodb+srv://user:" + rs(A + a + D, 14) + "@cluster0.abcd.mongodb.net",
    ],
    "PASSWORD": [
        lambda: "password=" + rs(A + a + D, R.randint(10, 16)),
        lambda: "PWD: " + rs(A + a + D, 12),
    ],
    "SECRET": [
        lambda: "api_key=" + rs(A + a + D, 30),
        lambda: "client_secret: " + rs(B64U, 32),
    ],
}

CARRIERS = [
    "Deploying the service today; {S} is set in the env.",
    "Please rotate {S} before Friday, thanks.",
    "The CI job failed because {S} was invalid.",
    "Here is the config: {S} (do not share).",
    "Support ticket: customer pasted {S} in the chat.",
    "readme note - export {S} to authenticate.",
    "Slack message: hey the token is {S} ok?",
    "# secrets.yaml\n{S}\n",
    "curl -H 'Authorization: Bearer {S}' https://api.example.com",
    "connection line {S} in production.",
]
# decoys that must NOT be flagged (precision)
DECOYS = [
    "The commit {H} fixed the bug in prod.",
    "Order id {U} shipped yesterday.",
    "We merged PR after review at {H}.",
    "The meeting is at 3pm near the old oak tree.",
    "Version 2.14.0 was released on Monday.",
    "The invoice total was 4820 dollars even.",
]


DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "proxy", "tests", "data"))
CORPUS_PATH = os.path.join(DATA_DIR, "secrets_corpus.txt")
TRUTH_PATH = os.path.join(DATA_DIR, "secrets_truth.json")


def generate():
    """Build the seeded corpus in memory. Returns (text, truth)."""
    lines, truth, offset = [], [], 0
    types = list(GENERATORS.keys())
    planted = 0
    target = 200
    while planted < target:
        # secret-bearing line
        typ = R.choice(types)
        # weight API_KEY more (it has many subtypes) but cover all
        secret = R.choice(GENERATORS[typ])()
        carrier = R.choice(CARRIERS)
        line = carrier.replace("{S}", secret)
        pos_in_line = line.index(secret)
        # for PASSWORD/SECRET, the detected span is the VALUE after the key
        val = secret
        if typ in ("PASSWORD", "SECRET"):
            val = secret.split("=", 1)[-1].split(":", 1)[-1].strip()
            pos_in_line = line.index(val, pos_in_line)
        truth.append({"start": offset + pos_in_line,
                      "end": offset + pos_in_line + len(val),
                      "type": typ, "value": val})
        planted += 1
        lines.append(line)
        offset += len(line) + 1  # newline
        # sprinkle a decoy line
        if R.random() < 0.7:
            d = R.choice(DECOYS).replace("{H}", rs(HEX, R.choice([7, 40]))) \
                .replace("{U}", "-".join([rs(HEX, 8), rs(HEX, 4), rs(HEX, 4),
                                          rs(HEX, 4), rs(HEX, 12)]))
            lines.append(d)
            offset += len(d) + 1

    text = "\n".join(lines) + "\n"
    # verify offsets are exact
    for t in truth:
        assert text[t["start"]:t["end"]] == t["value"], t
    return text, truth


def write(text, truth):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CORPUS_PATH, "w") as f:
        f.write(text)
    with open(TRUTH_PATH, "w") as f:
        json.dump(truth, f, indent=1)


def ensure():
    """Regenerate the corpus files if either is missing.

    The corpus holds format-valid synthetic secrets that trip provider secret
    scanners, so it is a generated artifact (gitignored, never committed). Test
    and eval code calls this so a fresh clone works without run_all.sh.
    """
    if os.path.exists(CORPUS_PATH) and os.path.exists(TRUTH_PATH):
        return
    text, truth = generate()
    write(text, truth)


def main():
    text, truth = generate()
    write(text, truth)
    print(f"wrote {len(truth)} planted secrets across {len(set(t['type'] for t in truth))} "
          f"types into {len(text)} chars")


if __name__ == "__main__":
    main()
