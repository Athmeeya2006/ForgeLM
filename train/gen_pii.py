"""Synthetic PII-redaction corpus generator.

The real-world job: a **local privacy firewall**. Before a user's text is sent
to a cloud LLM (or logged, or shared), a tiny on-device model rewrites it with
personal data masked - names, phone numbers, emails, street addresses, account
/ card / SSN-style numbers, dates of birth. Runs fully offline on a CPU, so
nothing sensitive ever leaves the machine.

We can't ship real personal data, so we *generate* it: fake entities from
seeded lists + format templates, injected into varied "carrier" text (emails,
support tickets, chat logs, form notes), plus benign negatives (TinyStories
prose) that contain no PII and must pass through unchanged. Because we generate
the text we know every span's location and type exactly - free perfect labels.

Task framing (seq2seq as plain LM): the model sees

    <|input|> ...text with PII... <|redact|> ...same text, entities masked... <|endoftext|>

and is trained (loss only on the target half) to reproduce the input with each
PII span replaced by a typed placeholder like [NAME], [PHONE], [EMAIL], etc.

Output: writes JSONL {input, target, spans} plus a packed .txt for LM training.
Held-out template families are reserved for eval so we measure generalization,
not memorization.

Usage:
    python train/gen_pii.py --n 60000 --out data/pii_train.jsonl
    python train/gen_pii.py --n 3000 --out data/pii_val.jsonl --split val
"""

from __future__ import annotations

import argparse
import json
import random

# ---------------------------------------------------------------------------
# Seed entity pools (small, obviously synthetic - no real people)
# ---------------------------------------------------------------------------

FIRST = ["Aiden", "Bella", "Caleb", "Diya", "Ethan", "Farah", "Grace", "Hiro",
         "Imani", "Jonas", "Kavya", "Liam", "Maya", "Noah", "Omar", "Priya",
         "Quinn", "Ravi", "Sofia", "Tariq", "Uma", "Victor", "Wei", "Xander",
         "Yara", "Zane", "Amara", "Ben", "Chloe", "Devon", "Elena", "Finn",
         "Gita", "Hannah", "Ibrahim", "Julia", "Karan", "Lucas", "Mira", "Nina"]
LAST = ["Smith", "Johnson", "Patel", "Kim", "Garcia", "Nguyen", "Muller",
        "Rossi", "Haddad", "Okafor", "Silva", "Cohen", "Anderson", "Reyes",
        "Ivanov", "Dubois", "Costa", "Fischer", "Yamamoto", "Osei", "Novak",
        "Khan", "Mensah", "Larsen", "Popov", "Tanaka", "Sharma", "Bauer"]
STREETS = ["Maple", "Oak", "Cedar", "Pine", "Elm", "Birch", "Willow", "Ash",
           "Sunset", "Lakeview", "Hill", "River", "Park", "Church", "Market",
           "King", "Queen", "Bridge", "Station", "Garden", "Meadow", "Forest"]
STREET_TYPE = ["St", "Ave", "Rd", "Blvd", "Ln", "Dr", "Way", "Ct", "Pl", "Ter"]
CITIES = ["Springfield", "Riverton", "Fairview", "Franklin", "Greenville",
          "Bristol", "Clinton", "Georgetown", "Salem", "Madison", "Auburn",
          "Kingston", "Ashford", "Brookline", "Camden", "Dover"]
STATES = ["CA", "NY", "TX", "WA", "IL", "MA", "CO", "OR", "GA", "NC", "AZ",
          "OH", "MI", "PA", "VA", "NJ"]
COMPANIES = ["Acme", "Globex", "Initech", "Umbra", "Nimbus", "Vertex", "Lumen",
             "Cobalt", "Solstice", "Ironclad", "Northwind", "Brightloom"]
EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "proton.me",
                 "example.com", "mail.com", "fastmail.com"]


# ---------------------------------------------------------------------------
# Entity generators -> (surface string, PII type label)
# ---------------------------------------------------------------------------

def g_name(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}", "NAME"

def g_first(r):
    return r.choice(FIRST), "NAME"

def g_phone(r):
    a, b, c = r.randint(200, 999), r.randint(200, 999), r.randint(0, 9999)
    fmt = r.choice([
        f"({a}) {b}-{c:04d}", f"{a}-{b}-{c:04d}", f"{a}.{b}.{c:04d}",
        f"+1 {a} {b} {c:04d}", f"{a}{b}{c:04d}",
    ])
    return fmt, "PHONE"

def g_email(r):
    f, l = r.choice(FIRST).lower(), r.choice(LAST).lower()
    sep = r.choice([".", "_", "", str(r.randint(1, 99))])
    return f"{f}{sep}{l}@{r.choice(EMAIL_DOMAINS)}", "EMAIL"

def g_address(r):
    num = r.randint(1, 9999)
    return (f"{num} {r.choice(STREETS)} {r.choice(STREET_TYPE)}, "
            f"{r.choice(CITIES)}, {r.choice(STATES)} {r.randint(10000, 99999)}"), "ADDRESS"

def g_card(r):
    grp = lambda: f"{r.randint(0, 9999):04d}"
    return f"{grp()} {grp()} {grp()} {grp()}", "CARD"

def g_ssn(r):
    return f"{r.randint(100, 899):03d}-{r.randint(10, 99):02d}-{r.randint(1000, 9999):04d}", "SSN"

def g_account(r):
    return "".join(str(r.randint(0, 9)) for _ in range(r.randint(8, 12))), "ACCOUNT"

def g_dob(r):
    m, d, y = r.randint(1, 12), r.randint(1, 28), r.randint(1950, 2010)
    fmt = r.choice([f"{m:02d}/{d:02d}/{y}", f"{y}-{m:02d}-{d:02d}",
                    f"{d}/{m}/{y}"])
    return fmt, "DOB"

ENTITY_FNS = [g_name, g_first, g_phone, g_email, g_address, g_card, g_ssn,
              g_account, g_dob]
PLACEHOLDER = {
    "NAME": "[NAME]", "PHONE": "[PHONE]", "EMAIL": "[EMAIL]",
    "ADDRESS": "[ADDRESS]", "CARD": "[CARD]", "SSN": "[SSN]",
    "ACCOUNT": "[ACCOUNT]", "DOB": "[DOB]",
}

# ---------------------------------------------------------------------------
# Carrier templates. {NAME}/{PHONE}/... are entity slots; families are split
# into train vs held-out so eval measures generalization to unseen phrasings.
# ---------------------------------------------------------------------------

TEMPLATES_TRAIN = [
    "Hi, my name is {NAME} and you can reach me at {PHONE}.",
    "Please update the account for {NAME}; the email on file is {EMAIL}.",
    "Ticket #{NUM}: customer {NAME} reports a billing issue. Call back at {PHONE}.",
    "Ship the order to {ADDRESS}. Contact: {EMAIL}.",
    "My card {CARD} was declined. Account holder: {NAME}.",
    "SSN {SSN} was entered incorrectly for {NAME}, DOB {DOB}.",
    "From: {NAME} <{EMAIL}>\nCall me on {PHONE} before noon.",
    "Hello team, {NAME} (born {DOB}) just moved to {ADDRESS}.",
    "Wire the refund to account {ACCOUNT} for {NAME}.",
    "Reminder: {NAME}'s appointment is confirmed. Phone: {PHONE}, email {EMAIL}.",
    "Applicant {NAME}, address {ADDRESS}, phone {PHONE}.",
    "Chat log - {NAME}: hey can you email me at {EMAIL}? thanks",
    "The invoice for {NAME} was sent to {EMAIL}; total due on {DOB}.",
    "Employee {NAME} (SSN {SSN}) submitted expenses; reimburse to {ACCOUNT}.",
    "Note: caller {NAME} at {PHONE} wants delivery to {ADDRESS}.",
]

TEMPLATES_HELDOUT = [
    "Kindly forward the documents to {NAME} via {EMAIL} or text {PHONE}.",
    "Patient record: {NAME}, DOB {DOB}, residing at {ADDRESS}.",
    "Fraud alert on card {CARD} belonging to {NAME}; verify at {PHONE}.",
    "Onboarding {NAME} today - personal email {EMAIL}, bank account {ACCOUNT}.",
    "URGENT: {NAME} ({PHONE}) disputes charge; SSN ends {SSN}.",
    "Meeting notes: {NAME} will relocate to {ADDRESS} next month.",
]

SLOT_GEN = {
    "NAME": g_name, "PHONE": g_phone, "EMAIL": g_email, "ADDRESS": g_address,
    "CARD": g_card, "SSN": g_ssn, "ACCOUNT": g_account, "DOB": g_dob,
}


def render(template: str, r: random.Random):
    """Fill slots; return (input_text, target_text, spans)."""
    inp, tgt, spans = [], [], []
    i = 0
    while i < len(template):
        if template[i] == "{":
            j = template.index("}", i)
            slot = template[i + 1:j]
            if slot == "NUM":
                s = str(r.randint(1000, 99999))
                inp.append(s); tgt.append(s)
            else:
                surface, typ = SLOT_GEN[slot](r)
                spans.append({"start": sum(len(p) for p in inp),
                              "text": surface, "type": typ})
                inp.append(surface)
                tgt.append(PLACEHOLDER[typ])
            i = j + 1
        else:
            inp.append(template[i]); tgt.append(template[i]); i += 1
    return "".join(inp), "".join(tgt), spans


def _split_sentences(text: str) -> list[str]:
    out, cur = [], []
    for ch in text:
        cur.append(ch)
        if ch in ".!?" :
            out.append("".join(cur).strip())
            cur = []
    if cur:
        out.append("".join(cur).strip())
    return [s for s in out if s]


def load_negatives(path: str, n: int, r: random.Random) -> list[str]:
    """Short benign passages (no PII) that must pass through unchanged.

    TinyStories items are whole stories (hundreds of chars); we chunk them into
    1-2 sentence passages so negatives match the length of the PII examples.
    """
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            buf = []
            for line in f:
                if "<|endoftext|>" in line:
                    story = " ".join(buf).strip()
                    buf = []
                    sents = _split_sentences(story)
                    i = 0
                    while i < len(sents):
                        take = r.randint(1, 2)
                        passage = " ".join(sents[i:i + take]).strip()
                        i += take
                        if 30 <= len(passage) <= 220:
                            out.append(passage)
                    if len(out) >= n * 4:
                        break
                else:
                    buf.append(line.strip())
    except FileNotFoundError:
        return []
    r.shuffle(out)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--out", default="data/pii_train.jsonl")
    ap.add_argument("--split", choices=["train", "val"], default="train")
    ap.add_argument("--neg-file", default="data/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--neg-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    r = random.Random(args.seed if args.split == "train" else args.seed + 777)
    templates = TEMPLATES_TRAIN if args.split == "train" else TEMPLATES_HELDOUT

    n_neg = int(args.n * args.neg_frac)
    negs = load_negatives(args.neg_file, n_neg, r)
    n_pos = args.n - len(negs)

    rows = []
    for _ in range(n_pos):
        inp, tgt, spans = render(r.choice(templates), r)
        rows.append({"input": inp, "target": tgt, "spans": spans})
    for story in negs:
        # negatives: input == target, no spans (pass-through)
        rows.append({"input": story, "target": story, "spans": []})
    r.shuffle(rows)

    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_span = sum(len(x["spans"]) for x in rows)
    print(f"wrote {args.out}: {len(rows):,} examples "
          f"({n_pos:,} with PII, {len(negs):,} negatives), "
          f"{n_span:,} labeled spans, {len(templates)} template family "
          f"({args.split})")


if __name__ == "__main__":
    main()
