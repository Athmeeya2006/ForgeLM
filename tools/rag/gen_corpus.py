"""Synthetic PII-heavy document corpus and questions for the RAG evaluation.

    python tools/rag/gen_corpus.py --out data/rag --seed 7

Writes (data/ is gitignored; this script is the source of truth):
  docs.jsonl       {"id", "kind", "text"}           about 300 documents
  questions.jsonl  {"id", "question", "answer", "answer_kind", "gold_doc",
                    "about_person": bool}           about 200 questions
  truth.json       {"pii": [every PII string in the corpus], "people": [...]}

A fictional company's support tickets, HR notes, invoices and customer emails
about 60 fictional people. People are referred to by different surface forms
across documents (full name, "Ms Sharma", "P. Sharma", first name only), so
the firewall's cross-chunk consistency is exercised. Answers are checkable
strings (an order number, a date, an amount, an email address, a phone number,
a person's name); about 60 percent of questions depend on a specific person
or account.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "train"))
from pii_pools import EMAIL_DOMAINS, FIRSTS, IN_AREAS, IN_CITIES, LASTS, US_CITIES  # noqa: E402

ISSUES = ["a delayed delivery", "a double charge", "a damaged package", "a login problem",
          "a missing refund", "a wrong item", "an address change"]
PRODUCTS = ["standing desk", "office chair", "monitor arm", "laptop stand", "desk lamp",
            "keyboard", "webcam", "headset"]
DEPTS = ["Finance", "Support", "Logistics", "Engineering", "Sales", "HR"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def person(r, used):
    while True:
        reg = r.choice(["in", "in", "an", "eu", "ea", "af", "la", "me"])
        first, last = r.choice(FIRSTS[reg]), r.choice(LASTS[reg])
        if " " in last or (first, last) in used or last in {l for _, l in used}:
            continue   # unique surnames keep "Ms <surname>" unambiguous
        used.add((first, last))
        a = first.lower().encode("ascii", "ignore").decode() or "user"
        b = last.lower().replace("'", "").encode("ascii", "ignore").decode() or "x"
        return {
            "first": first, "last": last, "name": f"{first} {last}",
            "title": r.choice(["Ms", "Mr", "Dr", "Mrs"]),
            "email": f"{a}.{b}@{r.choice(EMAIL_DOMAINS)}",
            "phone": r.choice([f"+91 {r.randint(70000, 99999)} {r.randint(10000, 99999)}",
                               f"({r.randint(201, 989)}) {r.randint(200, 999)}-{r.randint(1000, 9999)}"]),
            "address": r.choice([
                f"{r.randint(1, 999)}, {r.choice(IN_AREAS)}, {r.choice(IN_CITIES)} {r.randint(110001, 855999)}",
                f"{r.randint(10, 9999)} Oak Street, {r.choice(US_CITIES)}, CA {r.randint(90001, 96162)}"]),
            "account": "".join(str(r.randint(0, 9)) for _ in range(12)),
            "emp_id": f"E-{r.randint(1000, 9999)}",
        }


def variant(r, p):
    return r.choice([p["name"], p["name"], f"{p['title']} {p['last']}",
                     f"{p['first'][0]}. {p['last']}", p["first"]])


def date(r):
    return f"{r.randint(1, 28)} {r.choice(MONTHS)} 2026"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rag")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--people", type=int, default=60)
    args = ap.parse_args()
    r = random.Random(args.seed)
    used = set()
    people = [person(r, used) for _ in range(args.people)]
    docs, qs = [], []

    def add_q(q, a, kind, doc, about):
        qs.append({"id": f"q{len(qs)}", "question": q, "answer": a, "answer_kind": kind,
                   "gold_doc": doc, "about_person": about})

    # support tickets (100)
    for i in range(100):
        p = r.choice(people)
        t, order, issue, d = f"T-{1000 + i}", f"#{r.randint(10000, 99999)}", r.choice(ISSUES), date(r)
        nd = date(r)
        text = (f"Ticket {t}\nCustomer: {p['name']} <{p['email']}>, phone {p['phone']}\n"
                f"Issue: {issue} on order {order} ({r.choice(PRODUCTS)}).\n"
                f"Agent note: spoke with {variant(r, p)} on {d}; new delivery date {nd}. "
                f"Status: {r.choice(['open', 'resolved', 'escalated'])}.")
        did = f"ticket-{t}"
        docs.append({"id": did, "kind": "ticket", "text": text})
        if i % 2 == 0:
            add_q(f"Which order number is ticket {t} about?", order, "order", did, False)
        if i % 4 == 1:
            add_q(f"What is the email address of the customer who opened ticket {t}?",
                  p["email"], "email", did, True)
        if i % 4 == 3:
            add_q(f"What new delivery date was promised to {p['name']} in ticket {t}?", nd, "date", did, True)

    # HR notes (60)
    for i in range(60):
        p, m = r.choice(people), r.choice(people)
        if m is p:
            continue
        dept, start = r.choice(DEPTS), date(r)
        text = (f"HR note for employee {p['emp_id']}: {p['name']} joined {dept} on {start}. "
                f"Manager: {m['name']}. Emergency contact number {p['phone']}. "
                f"Salary account {p['account']}. {variant(r, p)} requested remote work on Fridays.")
        did = f"hr-{p['emp_id']}-{i}"
        docs.append({"id": did, "kind": "hr", "text": text})
        if i % 2 == 0:
            add_q(f"Who is the manager of employee {p['emp_id']}?", m["name"], "name", did, True)
        else:
            add_q(f"Which department did {p['name']} join?", dept, "dept", did, True)

    # invoices (80)
    for i in range(80):
        p = r.choice(people)
        inv, amt, due = f"INV-{2000 + i}", f"{r.randint(20, 4000)}.{r.randint(0, 99):02d}", date(r)
        text = (f"Invoice {inv}\nBilled to: {p['name']}\nAddress: {p['address']}\n"
                f"Items: {r.randint(1, 5)} x {r.choice(PRODUCTS)}\nTotal: USD {amt}\nDue: {due}\n"
                f"Pay to account {p['account']} or contact {p['email']}.")
        did = f"invoice-{inv}"
        docs.append({"id": did, "kind": "invoice", "text": text})
        if i % 3 == 0:
            add_q(f"What is the total on invoice {inv}?", amt, "amount", did, False)
        elif i % 3 == 1:
            add_q(f"When is invoice {inv} for {p['name']} due?", due, "date", did, True)

    # customer emails (60)
    for i in range(60):
        p = r.choice(people)
        order, prod = f"#{r.randint(10000, 99999)}", r.choice(PRODUCTS)
        text = (f"From: {p['name']} <{p['email']}>\nSubject: question about order {order}\n\n"
                f"Hi, this is {p['first']}. My {prod} from order {order} has not arrived. "
                f"Please call me on {p['phone']} or write back. Thanks, {variant(r, p)}")
        did = f"email-{i}"
        docs.append({"id": did, "kind": "email", "text": text})
        if i % 2 == 0:
            add_q(f"What phone number did the customer who wrote about order {order} give?",
                  p["phone"], "phone", did, True)
        else:
            add_q(f"Which product is missing from order {order}?", prod, "product", did, False)

    pii = sorted({v for p in people for v in (p["name"], p["email"], p["phone"], p["address"],
                                              p["account"])})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "docs.jsonl"), "w") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "questions.jsonl"), "w") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "truth.json"), "w") as f:
        json.dump({"pii": pii, "people": people}, f, ensure_ascii=False, indent=1)
    print(f"wrote {len(docs)} docs, {len(qs)} questions "
          f"({sum(q['about_person'] for q in qs)} about a person), {len(pii)} PII strings to {args.out}")


if __name__ == "__main__":
    main()
