"""Synthetic PII-redaction corpus generator (Phase 2).

The real-world job: a local privacy firewall. Before a user's text is sent to a
cloud LLM (or logged, or shared), a tiny on-device model rewrites it with
personal data masked. Runs fully offline on a CPU, so nothing sensitive leaves
the machine.

We generate the data so we know every span exactly (free perfect labels): fake
entities from seeded pools + format templates, injected into varied carrier
text (emails, tickets, chat, notes), plus benign negatives (TinyStories prose
and crafted hard negatives) that must pass through unchanged.

Task framing (seq2seq as plain LM), loss masked to the target half:

    <|input|> ...text with PII... <|redact|> ...text with PII masked... <|endoftext|>

Placeholder type set (bare form; the proxy adds numbering like [NAME_1]):
    NAME, PHONE, EMAIL, ADDRESS, ACCOUNT, CARD, SSN, DOB, ID
ID covers government identifiers (Aadhaar, PAN, IFSC).

Each row: {input, target, spans:[{start,text,type}], family}. `family` is the
template string (or a negative tag) so tools/check_pii_data.py can enforce that
no held-out family leaks into train. Repeated entity slots within a template
render to the SAME surface string (entity consistency), and every occurrence is
redacted.

Held-out template families (TEMPLATES_HELDOUT) are used ONLY for val/test,
never for train or tokenizer fitting.

Usage:
    python train/gen_pii.py --n 60000 --split train --out data/pii_train.jsonl
    python train/gen_pii.py --n 3000  --split val   --out data/pii_val.jsonl
    python train/gen_pii.py --n 2000  --split test  --out data/pii_test.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re

# ---------------------------------------------------------------------------
# Seed entity pools (small, obviously synthetic; western + Indian)
# ---------------------------------------------------------------------------

FIRST = ["Aiden", "Bella", "Caleb", "Diya", "Ethan", "Farah", "Grace", "Hiro",
         "Imani", "Jonas", "Kavya", "Liam", "Maya", "Noah", "Omar", "Priya",
         "Quinn", "Ravi", "Sofia", "Tariq", "Uma", "Victor", "Wei", "Xander",
         "Yara", "Zane", "Amara", "Chloe", "Devon", "Elena", "Finn", "Gita",
         "Hannah", "Ibrahim", "Julia", "Karan", "Lucas", "Nina", "Arjun",
         "Ananya", "Rohan", "Sneha", "Vikram", "Meera", "Aditya", "Isha",
         "Kabir", "Lakshmi", "Nikhil", "Pooja", "Rahul", "Sanya", "Tanvi",
         "Aarav", "Diksha", "Manish", "Neha", "Varun", "Zoya"]
LAST = ["Smith", "Johnson", "Patel", "Kim", "Garcia", "Nguyen", "Muller",
        "Rossi", "Haddad", "Okafor", "Silva", "Cohen", "Anderson", "Reyes",
        "Ivanov", "Dubois", "Costa", "Fischer", "Yamamoto", "Osei", "Novak",
        "Khan", "Mensah", "Larsen", "Popov", "Tanaka", "Sharma", "Bauer",
        "Iyer", "Nair", "Reddy", "Gupta", "Mehta", "Chowdhury", "Desai",
        "Rao", "Kulkarni", "Verma", "Joshi", "Banerjee", "Pillai", "Malhotra"]
STREETS = ["Maple", "Oak", "Cedar", "Pine", "Elm", "Birch", "Willow", "Ash",
           "Sunset", "Lakeview", "Hill", "River", "Park", "Church", "Market",
           "King", "Queen", "Bridge", "Station", "Garden", "Meadow", "Forest"]
STREET_TYPE = ["St", "Ave", "Rd", "Blvd", "Ln", "Dr", "Way", "Ct", "Pl", "Ter"]
CITIES = ["Springfield", "Riverton", "Fairview", "Franklin", "Greenville",
          "Bristol", "Clinton", "Georgetown", "Salem", "Madison", "Auburn",
          "Kingston", "Ashford", "Brookline", "Camden", "Dover"]
STATES = ["CA", "NY", "TX", "WA", "IL", "MA", "CO", "OR", "GA", "NC", "AZ",
          "OH", "MI", "PA", "VA", "NJ"]
IN_CITIES = ["Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Pune", "Delhi",
             "Kolkata", "Jaipur", "Ahmedabad", "Kochi", "Indore", "Nagpur"]
IN_AREAS = ["MG Road", "Sector 21", "Anna Nagar", "Banjara Hills", "Koramangala",
            "Salt Lake", "Andheri West", "Jubilee Hills", "Viman Nagar"]
EMAIL_DOMAINS = ["gmail.com", "outlook.com", "yahoo.com", "proton.me",
                 "example.com", "mail.com", "fastmail.com", "rediffmail.com"]
BANKS = ["HDFC", "ICIC", "SBIN", "AXIS", "KOTAK", "PUNB", "BARB", "CNRB"]


# ---------------------------------------------------------------------------
# Entity generators -> (surface string, PII type label)
# ---------------------------------------------------------------------------

def g_name(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}", "NAME"

def g_phone(r):
    style = r.random()
    if style < 0.4:  # US-style
        a, b, c = r.randint(200, 999), r.randint(200, 999), r.randint(0, 9999)
        fmt = r.choice([f"({a}) {b}-{c:04d}", f"{a}-{b}-{c:04d}",
                        f"{a}.{b}.{c:04d}", f"+1 {a} {b} {c:04d}"])
    else:  # Indian 10-digit, +91 / 0 / bare, common spacings
        n = f"{r.randint(6, 9)}{r.randint(0, 9)}{r.randint(0, 99999999):08d}"
        pre = r.choice(["+91 ", "+91-", "0", "", "+91"])
        fmt = r.choice([f"{pre}{n[:5]} {n[5:]}", f"{pre}{n}",
                        f"{pre}{n[:5]}-{n[5:]}", f"{pre} {n[:5]} {n[5:]}".strip()])
    return fmt, "PHONE"

def g_email(r):
    f, l = r.choice(FIRST).lower(), r.choice(LAST).lower()
    sep = r.choice([".", "_", "", str(r.randint(1, 99))])
    return f"{f}{sep}{l}@{r.choice(EMAIL_DOMAINS)}", "EMAIL"

def g_address(r):
    if r.random() < 0.5:  # US
        num = r.randint(1, 9999)
        return (f"{num} {r.choice(STREETS)} {r.choice(STREET_TYPE)}, "
                f"{r.choice(CITIES)}, {r.choice(STATES)} "
                f"{r.randint(10000, 99999)}"), "ADDRESS"
    # Indian, with 6-digit PIN
    return (f"{r.randint(1, 999)}, {r.choice(IN_AREAS)}, {r.choice(IN_CITIES)} "
            f"{r.randint(100000, 999999)}"), "ADDRESS"

def g_card(r):
    # real cards pass the Luhn checksum; generate a valid 16-digit number so the
    # regex fallback (which correctly Luhn-checks) recognizes it
    payload = [r.randint(0, 9) for _ in range(15)]
    s = 0
    for i, d in enumerate(reversed(payload)):
        if (i + 1) % 2 == 1:      # positions doubled relative to the check digit
            d *= 2
            if d > 9:
                d -= 9
        s += d
    check = (10 - (s % 10)) % 10
    digits = "".join(map(str, payload + [check]))
    return f"{digits[0:4]} {digits[4:8]} {digits[8:12]} {digits[12:16]}", "CARD"

def g_ssn(r):
    return (f"{r.randint(100, 899):03d}-{r.randint(10, 99):02d}-"
            f"{r.randint(1000, 9999):04d}"), "SSN"

def g_account(r):
    return "".join(str(r.randint(0, 9)) for _ in range(r.randint(9, 12))), "ACCOUNT"

def g_dob(r):
    m, d, y = r.randint(1, 12), r.randint(1, 28), r.randint(1950, 2010)
    fmt = r.choice([f"{m:02d}/{d:02d}/{y}", f"{y}-{m:02d}-{d:02d}",
                    f"{d}/{m}/{y}", f"{d:02d}-{m:02d}-{y}"])
    return fmt, "DOB"

def g_aadhaar(r):
    return (f"{r.randint(2, 9)}{r.randint(0, 999):03d} "
            f"{r.randint(0, 9999):04d} {r.randint(0, 9999):04d}"), "ID"

def g_pan(r):
    L = lambda: chr(r.randint(65, 90))
    return (f"{L()}{L()}{L()}{L()}{L()}{r.randint(0, 9999):04d}{L()}"), "ID"

def g_ifsc(r):
    return f"{r.choice(BANKS)}0{r.randint(0, 999999):06d}", "ID"

# type -> default generator (for numbered slot keys we strip trailing digits)
SLOT_GEN = {
    "NAME": g_name, "PHONE": g_phone, "EMAIL": g_email, "ADDRESS": g_address,
    "CARD": g_card, "SSN": g_ssn, "ACCOUNT": g_account, "DOB": g_dob,
    "ID": g_aadhaar, "AADHAAR": g_aadhaar, "PAN": g_pan, "IFSC": g_ifsc,
}
PLACEHOLDER = {
    "NAME": "[NAME]", "PHONE": "[PHONE]", "EMAIL": "[EMAIL]",
    "ADDRESS": "[ADDRESS]", "CARD": "[CARD]", "SSN": "[SSN]",
    "ACCOUNT": "[ACCOUNT]", "DOB": "[DOB]", "ID": "[ID]",
}

def _slot_type(key: str) -> str:
    """Map a slot key to its PII type. Trailing digits pick a distinct entity
    of the same type ({NAME} vs {NAME2}); AADHAAR/PAN/IFSC all mask as ID."""
    base = re.sub(r"\d+$", "", key)
    return {"AADHAAR": "ID", "PAN": "ID", "IFSC": "ID"}.get(base, base)


# ---------------------------------------------------------------------------
# Carrier templates. {NAME}/{PHONE}/... are entity slots; a repeated slot key
# within one template renders to the SAME surface (entity consistency) and both
# occurrences are redacted. {NUM} is a non-PII filler number.
# Families are split train vs held-out so eval measures generalization.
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
    "Employee {NAME} (Aadhaar {AADHAAR}) submitted expenses; reimburse to {ACCOUNT}.",
    "Note: caller {NAME} at {PHONE} wants delivery to {ADDRESS}.",
    "KYC for {NAME}: PAN {PAN}, bank IFSC {IFSC}, account {ACCOUNT}.",
    "{NAME} called about invoice {NUM}. I told {NAME} to email {EMAIL}.",
    "Please add {NAME} (phone {PHONE}) and cc {NAME} on the {NUM} order.",
    "Verify {NAME}: Aadhaar {AADHAAR}, DOB {DOB}, PIN address {ADDRESS}.",
    "Transfer from {NAME} to {NAME2}: use IFSC {IFSC} and account {ACCOUNT}.",
    "Support call: {NAME} ({PHONE}) could not log in; reset link sent to {EMAIL}.",
    "Delivery for {NAME} at {ADDRESS}; alternate contact {PHONE}.",
]

TEMPLATES_HELDOUT = [
    "Kindly forward the documents to {NAME} via {EMAIL} or text {PHONE}.",
    "Patient record: {NAME}, DOB {DOB}, residing at {ADDRESS}.",
    "Fraud alert on card {CARD} belonging to {NAME}; verify at {PHONE}.",
    "Onboarding {NAME} today - personal email {EMAIL}, bank account {ACCOUNT}.",
    "URGENT: {NAME} ({PHONE}) disputes charge; SSN ends {SSN}.",
    "Meeting notes: {NAME} will relocate to {ADDRESS} next month.",
    "Loan file for {NAME}: PAN {PAN}, Aadhaar {AADHAAR}, phone {PHONE}.",
    "Escalation: {NAME} emailed twice from {EMAIL}; call {NAME} at {PHONE}.",
    "New vendor {NAME}, IFSC {IFSC}, account {ACCOUNT}, GST address {ADDRESS}.",
]

# hard negatives: name-like common words as non-names, months, street words
# without an address, and non-PII digit strings. These pass through unchanged.
HARD_NEGATIVES = [
    "The meeting is in June and the budget review is in March.",
    "Please mark the invoice as paid and bill the client next week.",
    "We saw a robin and an amber sunset over the park.",
    "Order number {N4} shipped; quantity {N2} units, {N3} boxes.",
    "The bridge on Market street was closed for repairs.",
    "In the year {Y} the company grew by {N2} percent.",
    "She parked the car near the oak and walked to the station.",
    "Bill the amount to the project and file it under Q{Q}.",
    "The recipe needs {N1} cups of flour and {N2} eggs.",
    "Grace under pressure is what the coach wanted from the team.",
    "The train leaves at {H}:{MM} and arrives by noon.",
    "Add {N2} chairs and {N1} table to the meeting room on floor {N1}.",
    "May and April were busy, but the summer was calm.",
    "The park bench and the willow tree are on the hill.",
    "Ticket {N4} is about a broken link, not a billing issue.",
]


# Procedural carriers: thousands of unique contexts so the model must learn the
# general copy-and-mask operation instead of memorizing a handful of templates.
# Each PII type has several phrasings; an example is an opener plus 1-4 clauses
# (distinct types, NAME sometimes repeated for entity consistency) joined by
# varied connectors. Held-out generation uses the disjoint OPENERS_HELDOUT so
# eval still measures generalization to unseen phrasings.
OPENERS_TRAIN = ["Hi,", "Hello team,", "Please note,", "FYI,", "As discussed,",
                 "Quick note,", "Reminder:", "Heads up,", "Just confirming,",
                 "For the record,", "Following up,", "Regarding your query,",
                 "", "", "Hey,", "Good morning,", "Noting that", "Update:"]
OPENERS_HELDOUT = ["Dear team,", "To whom it may concern,", "Circling back,",
                   "Per our call,", "Flagging that", "One more thing,", "",
                   "Morning all,", "FYA,", "Context:"]
CLAUSES = {
    "NAME": ["my name is {NAME}", "this is {NAME}", "{NAME} here",
             "contact {NAME}", "please help {NAME}", "{NAME} will attend",
             "regards {NAME}", "the account holder is {NAME}",
             "customer {NAME}", "applicant {NAME}"],
    "PHONE": ["call me at {PHONE}", "my number is {PHONE}", "reach me on {PHONE}",
              "phone {PHONE}", "text {PHONE}", "mobile {PHONE}",
              "you can call {PHONE}"],
    "EMAIL": ["email me at {EMAIL}", "my email is {EMAIL}", "write to {EMAIL}",
              "cc {EMAIL}", "send it to {EMAIL}", "mail {EMAIL}"],
    "ADDRESS": ["I live at {ADDRESS}", "ship to {ADDRESS}",
                "the address is {ADDRESS}", "deliver to {ADDRESS}",
                "based at {ADDRESS}"],
    "CARD": ["my card is {CARD}", "card number {CARD}", "charge {CARD}",
             "the card on file is {CARD}"],
    "SSN": ["ssn {SSN}", "my ssn is {SSN}", "social {SSN}"],
    "ACCOUNT": ["account {ACCOUNT}", "acct no {ACCOUNT}",
                "transfer to {ACCOUNT}", "my account number is {ACCOUNT}"],
    "DOB": ["born {DOB}", "dob {DOB}", "date of birth {DOB}",
            "my birthday is {DOB}"],
    "ID": ["aadhaar {AADHAAR}", "pan {PAN}", "ifsc {IFSC}",
           "my pan is {PAN}", "aadhaar number {AADHAAR}", "id {AADHAAR}"],
}
CONNECTORS = [". ", "; ", ", and ", ". Also, ", ". ", " - ", ". Then ", ", "]


def make_procedural(r: random.Random, openers) -> str:
    """Assemble a random template string with {SLOT}s from the fragment pools."""
    n = r.randint(1, 4)
    types = list(CLAUSES.keys())
    r.shuffle(types)
    chosen = types[:n]
    clauses = []
    for i, t in enumerate(chosen):
        c = r.choice(CLAUSES[t])
        # occasionally reuse an earlier NAME for entity consistency
        if t == "NAME" and i > 0 and r.random() < 0.3:
            c = c.replace("{NAME}", "{NAME}")  # same key -> same surface
        clauses.append(c)
    opener = r.choice(openers)
    body = clauses[0]
    for c in clauses[1:]:
        body += r.choice(CONNECTORS) + c
    text = (opener + " " + body).strip() if opener else body
    if not text.endswith((".", "!", "?")):
        text += "."
    # capitalize first letter
    return text[0].upper() + text[1:] if text else text


def render(template: str, r: random.Random):
    """Fill slots; return (input_text, target_text, spans). Repeated slot keys
    reuse the same surface (entity consistency)."""
    inp, tgt, spans = [], [], []
    cache: dict[str, tuple[str, str]] = {}
    i = 0
    while i < len(template):
        if template[i] == "{":
            j = template.index("}", i)
            slot = template[i + 1:j]
            if slot == "NUM":
                s = str(r.randint(1000, 99999))
                inp.append(s); tgt.append(s)
            else:
                if slot in cache:
                    surface, typ = cache[slot]
                else:
                    surface, typ = SLOT_GEN[_slot_type(slot)](r)
                    cache[slot] = (surface, typ)
                spans.append({"start": sum(len(p) for p in inp),
                              "text": surface, "type": typ})
                inp.append(surface)
                tgt.append(PLACEHOLDER[typ])
            i = j + 1
        else:
            inp.append(template[i]); tgt.append(template[i]); i += 1
    return "".join(inp), "".join(tgt), spans


def render_hard_negative(template: str, r: random.Random) -> str:
    """Fill only non-PII numeric fillers; returns benign text with no PII."""
    out = template
    subs = {
        "{N1}": str(r.randint(1, 9)), "{N2}": str(r.randint(2, 40)),
        "{N3}": str(r.randint(2, 12)), "{N4}": str(r.randint(1000, 99999)),
        "{Y}": str(r.randint(1990, 2024)), "{Q}": str(r.randint(1, 4)),
        "{H}": str(r.randint(1, 12)), "{MM}": f"{r.randint(0, 59):02d}",
    }
    for k, v in subs.items():
        out = out.replace(k, v)
    return out


def _split_sentences(text: str) -> list[str]:
    out, cur = [], []
    for ch in text:
        cur.append(ch)
        if ch in ".!?":
            out.append("".join(cur).strip())
            cur = []
    if cur:
        out.append("".join(cur).strip())
    return [s for s in out if s]


def load_tinystories_negatives(path: str, n: int, r: random.Random) -> list[str]:
    """Short benign passages (no PII) from TinyStories, 1-2 sentences each."""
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
    ap.add_argument("--split", choices=["train", "val", "test"], default="train")
    ap.add_argument("--neg-file", default="data/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--neg-frac", type=float, default=0.25)
    ap.add_argument("--hard-neg-frac", type=float, default=0.10)
    ap.add_argument("--proc-frac", type=float, default=0.70,
                    help="fraction of TRAIN positives from procedural carriers")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed = {"train": args.seed, "val": args.seed + 777,
            "test": args.seed + 4242}[args.split]
    r = random.Random(seed)
    templates = TEMPLATES_TRAIN if args.split == "train" else TEMPLATES_HELDOUT
    openers = OPENERS_TRAIN if args.split == "train" else OPENERS_HELDOUT
    # diverse procedural carriers in TRAIN break template memorization; val/test
    # stay on the fixed held-out templates so the gate is clean and comparable
    proc_frac = args.proc_frac if args.split == "train" else 0.0

    n_soft_neg = int(args.n * args.neg_frac)
    n_hard_neg = int(args.n * args.hard_neg_frac)
    n_pos = args.n - n_soft_neg - n_hard_neg

    rows = []
    for _ in range(n_pos):
        if r.random() < proc_frac:
            tpl = make_procedural(r, openers)
            fam = "proc:" + args.split
        else:
            tpl = r.choice(templates)
            fam = tpl
        inp, tgt, spans = render(tpl, r)
        rows.append({"input": inp, "target": tgt, "spans": spans,
                     "family": fam})
    for _ in range(n_hard_neg):
        tpl = r.choice(HARD_NEGATIVES)
        text = render_hard_negative(tpl, r)
        rows.append({"input": text, "target": text, "spans": [],
                     "family": "neg:hard"})
    for story in load_tinystories_negatives(args.neg_file, n_soft_neg, r):
        rows.append({"input": story, "target": story, "spans": [],
                     "family": "neg:tinystories"})
    r.shuffle(rows)

    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_span = sum(len(x["spans"]) for x in rows)
    n_neg = sum(1 for x in rows if not x["spans"])
    print(f"wrote {args.out}: {len(rows):,} examples "
          f"({n_pos:,} PII, {n_hard_neg:,} hard-neg, "
          f"{n_neg - n_hard_neg:,} soft-neg), {n_span:,} spans, "
          f"{len(templates)} PII families ({args.split})")


if __name__ == "__main__":
    main()
