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
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# Entity pools (train/pii_pools.py): names from many regions, international
# phone / address / date / ID formats. The held-out TEMPLATE families below are
# unchanged; the frozen data/pii_test.jsonl is never regenerated.
# ---------------------------------------------------------------------------
from pii_pools import (BANKS_IFSC, EMAIL_DOMAINS, EU_ADDR, FIRSTS, IBAN_BANKS,  # noqa: E402
                       IN_AREAS, IN_BUILDINGS, IN_CITIES, IN_STATES, LASTS, TITLES,
                       UK_POSTAREAS, UK_STREETS, UK_TOWNS, US_CITIES, US_STATES,
                       US_STREET_TYPE, US_STREETS)

REGIONS = ["in", "in", "an", "an", "eu", "ea", "af", "la", "me"]  # sampling weights


def _person(r):
    reg = r.choice(REGIONS)
    return r.choice(FIRSTS[reg]), r.choice(LASTS[reg])


def _case(r, s, p_lower=0.0, p_upper=0.0):
    x = r.random()
    if x < p_lower:
        return s.lower()
    if x < p_lower + p_upper:
        return s.upper()
    return s


# ---------------------------------------------------------------------------
# Entity generators -> (surface, type) or (lead, surface, type). `lead` is
# non-PII text placed before the span (a title such as "Dr."), so the span
# covers the name only.
# ---------------------------------------------------------------------------

def g_name(r):
    first, last = _person(r)
    x = r.random()
    if x < 0.55:
        name = f"{first} {last}"
    elif x < 0.65:
        mid = r.choice(FIRSTS[r.choice(REGIONS)])
        name = f"{first} {mid} {last}"
    elif x < 0.72:
        name = f"{last}, {first}"                         # inverted
    elif x < 0.78:
        name = f"{first[0]}. {last}"                      # initial
    elif x < 0.86 and len(first) >= 4:
        name = first                                      # first name only
    else:
        name = f"{first} {last}"
    name = _case(r, name, p_lower=0.12, p_upper=0.04)
    if r.random() < 0.15:
        t = r.choice(TITLES)
        t = t.lower() if name.islower() and r.random() < 0.7 else t
        return t + " ", name, "NAME"
    return name, "NAME"


def g_phone(r):
    x = r.random()
    if x < 0.30:  # US / Canada
        a, b, c = r.randint(201, 989), r.randint(200, 999), r.randint(0, 9999)
        fmt = r.choice([f"({a}) {b}-{c:04d}", f"{a}-{b}-{c:04d}", f"{a}.{b}.{c:04d}",
                        f"+1 {a} {b} {c:04d}", f"+1-{a}-{b}-{c:04d}", f"{a}{b}{c:04d}",
                        f"{a}-{b}-{c:04d} ext. {r.randint(10, 999)}"])
    elif x < 0.65:  # India
        n = f"{r.randint(6, 9)}{r.randint(0, 9)}{r.randint(0, 99999999):08d}"
        pre = r.choice(["+91 ", "+91-", "0", "", "+91", "(+91) "])
        fmt = r.choice([f"{pre}{n[:5]} {n[5:]}", f"{pre}{n}", f"{pre}{n[:5]}-{n[5:]}",
                        f"{pre}{n[:3]} {n[3:6]} {n[6:]}"])
        if r.random() < 0.1:  # landline with STD code
            fmt = f"0{r.choice(['22', '80', '40', '44', '11', '33'])}-{r.randint(20000000, 69999999)}"
    elif x < 0.80:  # UK
        fmt = r.choice([f"+44 20 {r.randint(7000, 8999)} {r.randint(0, 9999):04d}",
                        f"020 {r.randint(7000, 8999)} {r.randint(0, 9999):04d}",
                        f"07{r.randint(100, 999)} {r.randint(100000, 999999)}",
                        f"+44 7{r.randint(100, 999)} {r.randint(100000, 999999)}",
                        f"+44 (0)161 {r.randint(100, 999)} {r.randint(0, 9999):04d}"])
    else:  # EU
        fmt = r.choice([f"+49 30 {r.randint(1000000, 99999999)}",
                        f"+49 1{r.randint(50, 79)} {r.randint(1000000, 9999999)}",
                        f"+33 {r.randint(1, 7)} {r.randint(10, 99)} {r.randint(10, 99)} {r.randint(10, 99)} {r.randint(10, 99)}",
                        f"+31 6 {r.randint(10000000, 99999999)}",
                        f"+34 6{r.randint(10, 99)} {r.randint(100, 999)} {r.randint(100, 999)}",
                        f"+39 3{r.randint(10, 99)} {r.randint(1000000, 9999999)}",
                        f"0{r.randint(30, 89)} {r.randint(100000, 9999999)}"])
    return fmt, "PHONE"


def g_email(r):
    first, last = _person(r)
    f, l = first.lower(), last.lower().replace(" ", "").replace("'", "")
    f = f.encode("ascii", "ignore").decode() or "user"
    l = l.encode("ascii", "ignore").decode() or "mail"
    local = r.choice([f"{f}.{l}", f"{f}_{l}", f"{f}{l}", f"{f[0]}{l}", f"{f}{r.randint(1, 99)}",
                      f"{f}.{l}{r.randint(1, 999)}", f"{l}.{f}", f"{f}+{r.choice(['work', 'news', 'shop'])}"])
    e = f"{local}@{r.choice(EMAIL_DOMAINS)}"
    return _case(r, e, p_upper=0.03), "EMAIL"


def _ordinal(n: int) -> str:
    sfx = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{sfx}"


def g_address(r):
    x = r.random()
    if x < 0.30:  # US
        num = r.randint(1, 9999)
        unit = r.choice(["", "", "", f", Apt {r.randint(1, 40)}{r.choice('ABCD')}", f" Suite {r.randint(100, 999)}"])
        a = (f"{num} {r.choice(US_STREETS)} {r.choice(US_STREET_TYPE)}{unit}, "
             f"{r.choice(US_CITIES)}, {r.choice(US_STATES)} {r.randint(10000, 99999)}")
    elif x < 0.65:  # India, with 6-digit PIN
        pin = r.randint(110001, 855999)
        city = r.choice(IN_CITIES)
        a = r.choice([
            f"{r.randint(1, 999)}, {r.choice(IN_AREAS)}, {city} {pin}",
            f"Flat {r.randint(101, 1204)}, {r.choice(IN_BUILDINGS)}, {r.choice(IN_AREAS)}, {city} - {pin}",
            f"H.No. {r.randint(1, 20)}-{r.randint(1, 99)}/{r.randint(1, 9)}, {r.choice(IN_AREAS)}, {city}, {r.choice(IN_STATES)} {pin}",
            f"#{r.randint(1, 300)}, {_ordinal(r.randint(1, 20))} Cross, {r.choice(IN_AREAS)}, {city} {pin}",
            f"{r.choice(IN_BUILDINGS)}, Plot {r.randint(1, 99)}, {r.choice(IN_AREAS)}, {city}, PIN {pin}",
        ])
    elif x < 0.82:  # UK
        pc = f"{r.choice(UK_POSTAREAS)} {r.randint(1, 9)}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}"
        a = f"{r.randint(1, 250)} {r.choice(UK_STREETS)}, {r.choice(UK_TOWNS)} {pc}"
    else:  # EU
        street, city, pcf = r.choice(EU_ADDR)
        pc = pcf.format(r.randint(0, 9999), r.randint(1, 99))
        a = r.choice([f"{street} {r.randint(1, 120)}, {pc} {city}", f"{r.randint(1, 120)} {street}, {pc} {city}"])
    return _case(r, a, p_lower=0.06), "ADDRESS"


def _luhn_digits(r, n):
    payload = [r.randint(0, 9) for _ in range(n - 1)]
    if n == 16:
        payload[0] = r.choice([4, 5, 6])
    s = 0
    for i, d in enumerate(reversed(payload)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        s += d
    return "".join(map(str, payload + [(10 - (s % 10)) % 10]))


def g_card(r):
    # real cards pass the Luhn checksum; generate valid numbers so the regex
    # fallback (which correctly Luhn-checks) recognizes them
    if r.random() < 0.12:  # Amex, 15 digits, 4-6-5
        d = _luhn_digits(r, 15)
        sep = r.choice([" ", "-", ""])
        return f"{d[:4]}{sep}{d[4:10]}{sep}{d[10:]}", "CARD"
    d = _luhn_digits(r, 16)
    sep = r.choice([" ", " ", "-", ""])
    return sep.join(d[i:i + 4] for i in range(0, 16, 4)), "CARD"


def g_ssn(r):
    a, b, c = r.randint(100, 899), r.randint(10, 99), r.randint(1000, 9999)
    return r.choice([f"{a:03d}-{b:02d}-{c:04d}", f"{a:03d}-{b:02d}-{c:04d}",
                     f"{a:03d} {b:02d} {c:04d}"]), "SSN"


def g_account(r):
    if r.random() < 0.3:  # IBAN
        cc, bank, n = r.choice(IBAN_BANKS)
        body = bank + "".join(str(r.randint(0, 9)) for _ in range(n))
        iban = f"{cc}{r.randint(10, 99)}{body}"
        if r.random() < 0.6:
            iban = " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))
        return iban, "ACCOUNT"
    return "".join(str(r.randint(0, 9)) for _ in range(r.randint(9, 16))), "ACCOUNT"


MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def g_dob(r):
    m, d, y = r.randint(1, 12), r.randint(1, 28), r.randint(1940, 2010)
    mn = MONTHS[m - 1]
    fmt = r.choice([f"{m:02d}/{d:02d}/{y}", f"{y}-{m:02d}-{d:02d}", f"{d}/{m}/{y}",
                    f"{d:02d}-{m:02d}-{y}", f"{d} {mn} {y}", f"{mn} {d}, {y}",
                    f"{_ordinal(d)} {mn[:3]} {y}", f"{y}/{m:02d}/{d:02d}", f"{d:02d}.{m:02d}.{y}",
                    f"{d:02d} {mn[:3]} {y}"])
    return fmt, "DOB"


def g_aadhaar(r):
    sep = r.choice([" ", " ", "-", ""])
    return (f"{r.randint(2, 9)}{r.randint(0, 999):03d}{sep}"
            f"{r.randint(0, 9999):04d}{sep}{r.randint(0, 9999):04d}"), "ID"


def g_pan(r):
    L = lambda: chr(r.randint(65, 90))  # noqa: E731
    return (f"{L()}{L()}{L()}{r.choice('PCHFATBLJG')}{L()}{r.randint(0, 9999):04d}{L()}"), "ID"


def g_ifsc(r):
    return f"{r.choice(BANKS_IFSC)}0{r.randint(0, 999999):06d}", "ID"


def g_govid(r):
    L = lambda: chr(r.randint(65, 90))  # noqa: E731
    return r.choice([
        f"{L()}{r.randint(1000000, 9999999)}",                                  # passport (IN)
        f"{r.randint(100000000, 999999999)}",                                   # passport (US)
        f"{L()}{L()} {r.randint(10, 99)} {r.randint(10, 99)} {r.randint(10, 99)} {r.choice('ABCD')}",  # UK NINO
        f"{L()}{L()}{L()}{r.randint(1000000, 9999999)}",                        # voter id (IN)
        f"{L()}{r.randint(100, 999)}-{r.randint(100, 999)}-{r.randint(100, 999)}",  # driver licence (US)
        f"{L()}{L()}{r.randint(10, 99)} {r.randint(2000, 2023)}{r.randint(1000000, 9999999)}",  # DL (IN)
    ]), "ID"


# type -> default generator (for numbered slot keys we strip trailing digits)
SLOT_GEN = {
    "NAME": g_name, "PHONE": g_phone, "EMAIL": g_email, "ADDRESS": g_address,
    "CARD": g_card, "SSN": g_ssn, "ACCOUNT": g_account, "DOB": g_dob,
    "ID": g_aadhaar, "AADHAAR": g_aadhaar, "PAN": g_pan, "IFSC": g_ifsc,
    "GOVID": g_govid,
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
    return {"AADHAAR": "ID", "PAN": "ID", "IFSC": "ID", "GOVID": "ID"}.get(base, base)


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
    # v2 additions: generic dates, versions and codes, name-like words
    "The quarterly review is on {D} {MON} {Y}; slides are due a week before.",
    "Release {N1}.{N2}.{N3} shipped on {Y}-{M2}-{D2} with {N2} bug fixes.",
    "Will and Hope are names of the two boats in the harbour.",
    "Invoice INV-{N4} for {N2} licences is due in {MON}.",
    "The conference in Chennai starts on {MON} {D}, {Y}.",
    "Room {N3}{N1} on floor {N1} is booked from {H}:{MM} to {H}:{MM}.",
    "The SKU is AB-{N4}-X and the batch number is {N4}.",
    "Mark the box fragile and ship it with Apple and Amazon parcels.",
    "Rose and Jasmine plants need water twice a week in {MON}.",
    # v2: form-field labels and business reference numbers are not PII
    "Emergency contact: see the HR portal. Status: open.",
    "Agent note: escalated to tier {N1}. Priority: high.",
    "Ticket T-{N4} was merged into ticket T-{N4}.",
    "Order #{N4} was split into two shipments; order #{N4} is pending.",
    "Invoice INV-{N4} totals USD {N4}.{MM} and is due in {MON}.",
    "Reference REF-{N4}, batch {N4}, case number {N4}.",
    "Status: resolved. Resolution code {N3}. Queue: billing.",
    "Subject: question about order #{N4}",
    "Items: {N1} x desk lamp, {N1} x keyboard. Total: USD {N4}.{MM}",
    "Manager approval required for refunds above USD {N4}.",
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
           "my pan is {PAN}", "aadhaar number {AADHAAR}", "id {AADHAAR}",
           "passport no. {GOVID}", "licence {GOVID}", "NI number {GOVID}",
           "voter id {GOVID}", "the ID on the form was {GOVID}"],
}
# extra phrasings per type (train only), for context diversity
for _t, _extra in {
    "NAME": ["I spoke with {NAME} yesterday", "{NAME} approved the request",
             "the patient, {NAME}, was discharged", "thanks, {NAME}",
             "assigned to {NAME}", "{NAME} (cc'd) will follow up", "signed: {NAME}",
             "ping {NAME} on slack", "{NAME} is out of office", "per {NAME}'s note",
             "the tenant {NAME} called", "dear {NAME}", "from {NAME}"],
    "PHONE": ["whatsapp {PHONE}", "ph: {PHONE}", "tel {PHONE}", "his cell is {PHONE}",
              "call back on {PHONE}", "landline {PHONE}", "the number {PHONE} is wrong"],
    "EMAIL": ["reply to {EMAIL}", "login email {EMAIL}", "her address is {EMAIL}",
              "forwarded from {EMAIL}", "contact: {EMAIL}", "<{EMAIL}>"],
    "ADDRESS": ["shipping address: {ADDRESS}", "moved to {ADDRESS}", "residing at {ADDRESS}",
                "billing address {ADDRESS}", "office at {ADDRESS}", "pick up from {ADDRESS}"],
    "CARD": ["paid with {CARD}", "card ending in the number {CARD}", "visa {CARD}",
             "refund to card {CARD}", "cc# {CARD}"],
    "SSN": ["social security number {SSN}", "SSN: {SSN}", "her ssn was {SSN}"],
    "ACCOUNT": ["IBAN {ACCOUNT}", "a/c {ACCOUNT}", "credit account {ACCOUNT}",
                "beneficiary account {ACCOUNT}", "savings account no. {ACCOUNT}"],
    "DOB": ["born on {DOB}", "D.O.B. {DOB}", "birth date: {DOB}", "who was born {DOB}",
            "DOB - {DOB}", "date-of-birth {DOB}"],
}.items():
    CLAUSES[_t] = CLAUSES[_t] + _extra

# v2 (train only): interrogative and imperative contexts. The v1 carriers were
# almost all declarative, and the encoder missed names in questions such as
# "does <name> have ...". Written generically; the RAG and agent benchmark
# phrasings are deliberately not copied (those sets stay unseen).
CLAUSES["NAME"] = CLAUSES["NAME"] + [
    "can you check whether {NAME} paid", "does {NAME} still work here",
    "what did {NAME} order last month", "how often has {NAME} called us",
    "is {NAME} on the call today", "why was {NAME} charged twice",
    "when did {NAME} last log in", "where should we send {NAME}'s parcel",
    "which plan is {NAME} on", "has {NAME} replied yet", "remind {NAME} about the renewal",
    "look up {NAME} in the system", "who approved {NAME}'s request",
    "please ask {NAME} to confirm", "find everything we have on {NAME}",
    "can {NAME} get a refund", "did {NAME} sign the contract", "show me {NAME}'s history",
]
for _t, _extra in {
    "PHONE": ["what number does the customer use, {PHONE}?", "is {PHONE} still reachable"],
    "EMAIL": ["can you write to {EMAIL} instead", "is {EMAIL} the right address"],
    "ACCOUNT": ["which branch holds account {ACCOUNT}", "is {ACCOUNT} overdrawn"],
}.items():
    CLAUSES[_t] = CLAUSES[_t] + _extra

# structured carriers (train only): forms, key-value lines, CSV, JSON
STRUCTURED_TRAIN = [
    "Name: {NAME}\nPhone: {PHONE}\nEmail: {EMAIL}",
    "Full name: {NAME}\nDOB: {DOB}\nAddress: {ADDRESS}",
    "customer_name,email,phone\n{NAME},{EMAIL},{PHONE}",
    '\x01"name": "{NAME}", "email": "{EMAIL}", "dob": "{DOB}"\x02',   # literal { }
    "Applicant | {NAME} | PAN {PAN} | Aadhaar {AADHAAR}",
    "Beneficiary: {NAME}; IFSC: {IFSC}; A/C: {ACCOUNT}",
    "Card holder: {NAME}\nCard no: {CARD}",
    "Patient: {NAME} | DOB: {DOB} | Tel: {PHONE}",
    "To: {EMAIL}\nSubject: invoice {NUM}\n\nHi {NAME}, please find the invoice attached.",
    "id,ssn,address\n{NUM},{SSN},\"{ADDRESS}\"",
    "Employee: {NAME} ({GOVID}), personal mail {EMAIL}",
]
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


def render(template: str, r: random.Random, case: str | None = None):
    """Fill slots; return (input_text, target_text, spans). Repeated slot keys
    reuse the same surface (entity consistency). case='lower'/'upper' applies
    to the whole example's text (carrier and entities, not the placeholders),
    for chat-style lowercase and shouted ALL CAPS inputs."""
    def cs(x: str) -> str:
        if case == "lower":
            return x.lower()
        if case == "upper":
            return x.upper()
        return x

    inp, tgt, spans = [], [], []
    cache: dict[str, tuple[str, str, str]] = {}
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
                    lead, surface, typ = cache[slot]
                else:
                    out = SLOT_GEN[_slot_type(slot)](r)
                    lead, surface, typ = out if len(out) == 3 else ("", *out)
                    lead, surface = cs(lead), cs(surface)
                    cache[slot] = (lead, surface, typ)
                if lead:
                    inp.append(lead); tgt.append(lead)
                spans.append({"start": sum(len(p) for p in inp),
                              "text": surface, "type": typ})
                inp.append(surface)
                tgt.append(PLACEHOLDER[typ])
            i = j + 1
        else:
            ch = cs(template[i])
            inp.append(ch); tgt.append(ch); i += 1
    # \x01 / \x02 stand for literal braces in templates (same length, so
    # span offsets are unchanged)
    unb = lambda x: x.replace("\x01", "{").replace("\x02", "}")  # noqa: E731
    return unb("".join(inp)), unb("".join(tgt)), spans


def row_ok(inp: str, tgt: str, spans: list) -> bool:
    """Same rules as tools/check_pii_data.py: every occurrence of an entity
    value is a span, no value is left verbatim in the target, one type per
    value, and case transforms kept lengths (offsets stay exact)."""
    by = {}
    for sp in spans:
        if inp[sp["start"]:sp["start"] + len(sp["text"])] != sp["text"]:
            return False
        by.setdefault(sp["text"], []).append(sp["type"])
    for text, types in by.items():
        if len(set(types)) > 1 or inp.count(text) > len(types):
            return False
        if len(text) >= 3 and text in tgt:
            return False
    return True


def render_hard_negative(template: str, r: random.Random) -> str:
    """Fill only non-PII numeric fillers; returns benign text with no PII."""
    out = template
    subs = {
        "{N1}": str(r.randint(1, 9)), "{N2}": str(r.randint(2, 40)),
        "{N3}": str(r.randint(2, 12)), "{N4}": str(r.randint(1000, 99999)),
        "{Y}": str(r.randint(1990, 2024)), "{Q}": str(r.randint(1, 4)),
        "{H}": str(r.randint(1, 12)), "{MM}": f"{r.randint(0, 59):02d}",
        "{D}": str(r.randint(1, 28)), "{D2}": f"{r.randint(1, 28):02d}",
        "{M2}": f"{r.randint(1, 12):02d}", "{MON}": r.choice(MONTHS),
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
    ap.add_argument("--struct-frac", type=float, default=0.10,
                    help="fraction of TRAIN positives from structured carriers")
    ap.add_argument("--lower-frac", type=float, default=0.06,
                    help="fraction of TRAIN/VAL positives rendered all lowercase")
    ap.add_argument("--upper-frac", type=float, default=0.02,
                    help="fraction of TRAIN/VAL positives rendered ALL CAPS")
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
    struct_frac = args.struct_frac if args.split == "train" else 0.0
    # case transforms on train/val only; the frozen test file is never rewritten
    lower = args.lower_frac if args.split != "test" else 0.0
    upper = args.upper_frac if args.split != "test" else 0.0
    for _ in range(n_pos):
        for _try in range(20):
            x = r.random()
            if x < proc_frac:
                tpl = make_procedural(r, openers)
                fam = "proc:" + args.split
            elif x < proc_frac + struct_frac:
                tpl = r.choice(STRUCTURED_TRAIN)
                fam = "struct:train"
            else:
                tpl = r.choice(templates)
                fam = tpl
            y = r.random()
            case = "lower" if y < lower else "upper" if y < lower + upper else None
            inp, tgt, spans = render(tpl, r, case)
            if row_ok(inp, tgt, spans):
                break
        else:
            raise SystemExit("could not render a consistent row in 20 tries")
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
