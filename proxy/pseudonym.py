"""Consistent, format-preserving pseudonyms (style="pseudonym").

Instead of "[NAME_1]" the upstream LLM sees a realistic stand-in ("Anita Rao"),
so it keeps the context it needs (locale, gender where the first name reveals
it, the shape of a phone or card number) and answers better. The mapping is
fake -> original, so restore() and StreamRestorer work unchanged.

Determinism: a value's pseudonym is HMAC(secret, type|value) indexed into a
pool (or used as a digit stream), so the same original gets the same stand-in
across requests in one process. That keeps multi-turn chats consistent and
keeps the upstream prompt cache warm. The secret is random per process unless
FIREWALL_PSEUDONYM_KEY is set (set it to keep pseudonyms stable across
restarts).

Fakes are chosen to be implausible as real identifiers where a format allows
it: SSNs use the never-issued 9xx area, emails use the reserved example.*
domains, card numbers are Luhn-valid but random. Types without a sensible fake
(secrets, network ids, ...) keep the numbered placeholder.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets as _secrets

_KEY = os.environ.get("FIREWALL_PSEUDONYM_KEY", "").encode() or \
    _secrets.token_bytes(32)

# ---- name pools (first names split by gender for a like-for-like swap) ----
IN_FEMALE = ["Anita", "Kavya", "Meera", "Pooja", "Divya", "Sneha", "Lakshmi",
             "Nisha", "Ritu", "Swati", "Deepa", "Isha", "Neha", "Shreya",
             "Aditi", "Bhavna", "Gayatri", "Jyoti", "Pallavi", "Radhika"]
IN_MALE = ["Arjun", "Rohan", "Vikram", "Rahul", "Karan", "Suresh", "Anil",
           "Manoj", "Nikhil", "Sanjay", "Varun", "Aditya", "Harish", "Kiran",
           "Pranav", "Rajesh", "Siddharth", "Tarun", "Vivek", "Yash"]
IN_LAST = ["Rao", "Iyer", "Nair", "Menon", "Kulkarni", "Desai", "Joshi",
           "Patil", "Reddy", "Bose", "Chatterjee", "Malhotra", "Kapoor",
           "Bhat", "Pillai", "Saxena", "Trivedi", "Mehta", "Ghosh", "Shetty"]
W_FEMALE = ["Emily", "Hannah", "Olivia", "Grace", "Sophie", "Claire", "Laura",
            "Rachel", "Megan", "Natalie", "Alice", "Julia", "Sarah", "Diana",
            "Fiona", "Helen", "Irene", "Karen", "Lucy", "Nora"]
W_MALE = ["Daniel", "Thomas", "Ethan", "Lucas", "Owen", "Peter", "Simon",
          "Victor", "Adam", "Brian", "Colin", "Derek", "Edward", "Frank",
          "Gavin", "Henry", "Ian", "Jacob", "Kevin", "Martin"]
W_LAST = ["Walker", "Bennett", "Carter", "Foster", "Hayes", "Morgan",
          "Palmer", "Reed", "Sutton", "Turner", "Ward", "Ellis", "Graham",
          "Holland", "Lambert", "Marsh", "Norris", "Porter", "Quinn", "Shaw"]

# Recognition lists for the ORIGINAL name: locale and gender are guessed from
# the first token. Unknown -> locale from the last token, gender neutral.
_KNOWN_IN_F = set(IN_FEMALE) | {
    "Priya", "Ananya", "Aishwarya", "Asha", "Geeta", "Kajal", "Kiran",
    "Manisha", "Nandini", "Preeti", "Rekha", "Sakshi", "Sunita", "Tanvi",
    "Uma", "Vandana", "Sita", "Sushma", "Shalini", "Rani", "Rupa", "Anjali",
    "Kavita", "Madhuri", "Nirmala", "Poonam", "Savita", "Shobha", "Usha"}
_KNOWN_IN_M = set(IN_MALE) | {
    "Amit", "Ravi", "Vijay", "Ramesh", "Rakesh", "Mahesh", "Ajay", "Deepak",
    "Ashok", "Sunil", "Raj", "Sachin", "Rohit", "Gaurav", "Abhishek",
    "Akash", "Arvind", "Dinesh", "Ganesh", "Hari", "Jayesh", "Mohan",
    "Naveen", "Prakash", "Rajiv", "Satish", "Vinod", "Ankit", "Kunal"}
_KNOWN_IN_LAST = set(IN_LAST) | {
    "Sharma", "Verma", "Gupta", "Singh", "Kumar", "Patel", "Shah", "Agarwal",
    "Mishra", "Pandey", "Yadav", "Jain", "Chopra", "Banerjee", "Mukherjee",
    "Das", "Naidu", "Krishnan", "Subramanian", "Chauhan", "Thakur", "Sinha"}
_KNOWN_W_F = set(W_FEMALE) | {
    "Mary", "Jennifer", "Linda", "Elizabeth", "Susan", "Jessica", "Sarah",
    "Lisa", "Nancy", "Betty", "Sandra", "Ashley", "Kimberly", "Donna",
    "Michelle", "Amanda", "Melissa", "Stephanie", "Rebecca", "Anna", "Emma"}
_KNOWN_W_M = set(W_MALE) | {
    "James", "John", "Robert", "Michael", "William", "David", "Richard",
    "Joseph", "Charles", "Christopher", "Matthew", "Anthony", "Mark",
    "Steven", "Paul", "Andrew", "Joshua", "George", "Kenneth", "Ryan"}

_IN_STREETS = ["MG Road", "Station Road", "Park Street", "Lake View Road",
               "Temple Street", "Gandhi Nagar", "Nehru Marg", "Church Road"]
_IN_CITIES = ["Pune", "Nagpur", "Mysuru", "Indore", "Kochi", "Jaipur",
              "Lucknow", "Surat"]
_W_STREETS = ["Maple St", "Oak Ave", "Cedar Ln", "Pine Rd", "Elm Dr",
              "Birch Way", "Willow Ct", "Aspen Blvd"]
_W_CITIES = [("Springfield", "IL"), ("Riverton", "WY"), ("Fairview", "OR"),
             ("Georgetown", "TX"), ("Franklin", "TN"), ("Madison", "WI")]


def _digest(kind: str, value: str, salt: int = 0) -> bytes:
    msg = f"{kind}|{salt}|{value}".encode("utf-8")
    return hmac.new(_KEY, msg, hashlib.sha256).digest()


def _digits(kind: str, value: str, salt: int):
    """Endless deterministic digit stream for (kind, value, salt)."""
    block = 0
    while True:
        for b in _digest(kind, value, salt * 1000 + block):
            yield b % 10
        block += 1


def _pick(pool, kind, value, salt):
    d = _digest(kind, value, salt)
    return pool[int.from_bytes(d[:4], "big") % len(pool)]


def _luhn_fix(digits: list) -> list:
    """Set the last digit so the whole sequence passes Luhn."""
    body = digits[:-1]
    total = 0
    for i, d in enumerate(reversed(body)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    digits[-1] = (10 - total % 10) % 10
    return digits


def _reshape(value: str, kind: str, salt: int, keep_prefix: int = 0,
             first_digit=None, luhn: bool = False) -> str:
    """Replace digits in `value` with deterministic random digits, keeping
    every non-digit (spaces, dashes, +, letters) and the first `keep_prefix`
    digits in place."""
    gen = _digits(kind, value, salt)
    positions = [i for i, c in enumerate(value) if c.isdigit()]
    new = [int(value[i]) for i in positions]
    for j in range(keep_prefix, len(new)):
        new[j] = next(gen)
    if first_digit is not None and len(new) > keep_prefix:
        new[keep_prefix] = first_digit(next(gen))
    if luhn and new:
        new = _luhn_fix(new)
    out = list(value)
    for i, d in zip(positions, new):
        out[i] = str(d)
    return "".join(out)


def _name(value: str, salt: int) -> str:
    toks = value.split()
    first = toks[0] if toks else value
    last = toks[-1] if len(toks) > 1 else ""
    if first in _KNOWN_IN_F or first in _KNOWN_IN_M:
        indian = True
    elif first in _KNOWN_W_F or first in _KNOWN_W_M:
        indian = False
    else:
        indian = last in _KNOWN_IN_LAST
    if first in _KNOWN_IN_F or first in _KNOWN_W_F:
        fpool = IN_FEMALE if indian else W_FEMALE
    elif first in _KNOWN_IN_M or first in _KNOWN_W_M:
        fpool = IN_MALE if indian else W_MALE
    else:
        fpool = (IN_FEMALE + IN_MALE) if indian else (W_FEMALE + W_MALE)
    lpool = IN_LAST if indian else W_LAST
    f = _pick(fpool, "NAME_F", value, salt)
    if len(toks) == 1:
        return f
    return f"{f} {_pick(lpool, 'NAME_L', value, salt)}"


def _email(value: str, salt: int) -> str:
    local = value.split("@", 1)[0]
    indian = any(n.lower() in local.lower() for n in
                 list(_KNOWN_IN_LAST)[:40] + ["priya", "rahul", "amit"])
    f = _pick(IN_FEMALE + IN_MALE if indian else W_FEMALE + W_MALE,
              "EMAIL_F", value, salt).lower()
    last = _pick(IN_LAST if indian else W_LAST, "EMAIL_L", value, salt).lower()
    dom = _pick(["example.com", "example.org", "example.net"], "EMAIL_D",
                value, salt)
    return f"{f}.{last}@{dom}"


def _address(value: str, salt: int) -> str:
    if re.search(r"\b\d{6}\b", value):          # Indian PIN code
        n = 1 + int.from_bytes(_digest("ADDR_N", value, salt)[:2], "big") % 400
        street = _pick(_IN_STREETS, "ADDR_S", value, salt)
        city = _pick(_IN_CITIES, "ADDR_C", value, salt)
        pin = "4" + "".join(str(next(_digits("ADDR_P", value, salt)))
                            for _ in range(5))
        return f"{n}, {street}, {city} {pin}"
    n = 100 + int.from_bytes(_digest("ADDR_N", value, salt)[:2], "big") % 9800
    street = _pick(_W_STREETS, "ADDR_S", value, salt)
    city, st = _pick(_W_CITIES, "ADDR_C", value, salt)
    z = "".join(str(next(_digits("ADDR_Z", value, salt))) for _ in range(5))
    return f"{n} {street}, {city}, {st} {z}"


def _dob(value: str, salt: int) -> str:
    """Shift day and month inside valid ranges, keep the separators and the
    year (age is usually the useful context)."""
    parts = re.split(r"([-/.])", value)
    if sum(p.isdigit() for p in parts) != 3:
        return _reshape(value, "DOB", salt)
    gen = _digits("DOB", value, salt)
    out = []
    for p in parts:
        if not p.isdigit() or len(p) == 4:
            out.append(p)                   # separators and the year kept
            continue
        # a part > 12 can only be a day; anything else gets a value that is
        # valid as either day or month, so the date stays well-formed
        hi = 28 if int(p) > 12 else 12
        v = 1 + (next(gen) * 10 + next(gen)) % hi
        out.append(f"{v:0{len(p)}d}")
    return "".join(out)


def _id(value: str, salt: int) -> str:
    v = value.strip()
    if re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", v):              # PAN
        gen = _digest("PAN", value, salt)
        letters = [chr(65 + b % 26) for b in gen[:6]]
        digs = "".join(str(b % 10) for b in gen[6:10])
        # keep the 4th char (holder type: P person, C company, ...)
        return "".join(letters[:3]) + v[3] + letters[3] + digs + letters[4]
    if re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", v):            # IFSC
        gen = _digest("IFSC", value, salt)
        return v[:4] + "0" + "".join(str(b % 10) for b in gen[:6])
    # Aadhaar-like: real numbers never start with 0 or 1
    return _reshape(value, "ID", salt, first_digit=lambda d: 2 + d % 8)


def fake(etype: str, value: str, salt: int = 0) -> str | None:
    """Pseudonym for (etype, value), or None when the type keeps a
    placeholder. `salt` > 0 asks for an alternative (used on collision)."""
    if etype == "NAME":
        return _name(value, salt)
    if etype == "EMAIL":
        return _email(value, salt)
    if etype == "PHONE":
        # keep country code / leading digits shape, mobile-looking first digit
        keep = 2 if value.lstrip().startswith("+") else 0
        return _reshape(value, "PHONE", salt, keep_prefix=keep,
                        first_digit=(lambda d: 7 + d % 3) if keep else None)
    if etype == "CARD":
        return _reshape(value, "CARD", salt, keep_prefix=1, luhn=True)
    if etype == "SSN":
        return _reshape(value, "SSN", salt, first_digit=lambda d: 9)
    if etype in ("ACCOUNT",):
        return _reshape(value, etype, salt, first_digit=lambda d: 1 + d % 9)
    if etype == "ADDRESS":
        return _address(value, salt)
    if etype == "DOB":
        return _dob(value, salt)
    if etype == "ID":
        return _id(value, salt)
    return None


class Pseudonymizer:
    """Per-request allocator: one stand-in per distinct (type, value), never
    equal to any original in the request and never reused for a different
    value. Mapping is fake -> original (plus first/last-name aliases)."""

    def __init__(self, avoid: str = ""):
        self._avoid = avoid           # concatenated originals: never emit these
        self._seen: dict[tuple, str] = {}
        self._used: set[str] = set()
        self.mapping: dict[str, str] = {}
        self.aliases: dict[str, str] = {}

    def add_context(self, text: str):
        self._avoid += "\n" + text

    def get(self, etype: str, value: str) -> str | None:
        key = (etype, value)
        if key in self._seen:
            return self._seen[key]
        for salt in range(12):
            f = fake(etype, value, salt)
            if f is None:
                return None
            if f in self._used or f == value or f in self._avoid:
                continue
            self._seen[key] = f
            self._used.add(f)
            self.mapping[f] = value
            if etype == "NAME":
                self._alias(f, value)
            return f
        return None

    def _alias(self, fake_name: str, original: str):
        """Let a later bare "Anita" in the answer restore to "Priya". An alias
        that would be ambiguous (two people share a fake first name) is
        dropped rather than guessed."""
        ft, ot = fake_name.split(), original.split()
        if len(ft) < 2 or len(ot) < 2:
            return
        for f, o in ((ft[0], ot[0]), (ft[-1], ot[-1])):
            if re.search(r"(?<![0-9A-Za-z])" + re.escape(f) +
                         r"(?![0-9A-Za-z])", self._avoid):
                continue            # the word really occurs in the input
            if f in self.aliases and self.aliases[f] != o:
                self.aliases[f] = None
            elif f not in self.aliases:
                self.aliases[f] = o

    def restore_mapping(self) -> dict:
        mp = dict(self.mapping)
        for f, o in self.aliases.items():
            if o is not None and f not in mp:
                mp[f] = o
        return mp
