"""Generate a small, self-contained training corpus (data/sample.txt).

This is a deterministic, procedurally-composed "tiny stories"-style corpus so
the training pipeline runs out of the box without downloading anything. It has
enough recurring structure for a tiny byte-level model to learn n-gram patterns
during a smoke run. For genuinely coherent samples, train on TinyStories
instead (point train.py --data at it).
"""
import os
import random

random.seed(1337)

names = ["Mia", "Tom", "Ben", "Lily", "Sam", "Anna", "Leo", "Zoe", "Max", "Ivy"]
animals = ["cat", "dog", "frog", "bird", "fox", "duck", "bear", "fish", "bug", "owl"]
places = ["park", "house", "garden", "pond", "hill", "wood", "barn", "shop", "lake", "farm"]
adjs = ["little", "happy", "small", "big", "kind", "quick", "soft", "brave", "tiny", "warm"]
objs = ["ball", "box", "cake", "hat", "cup", "kite", "book", "shell", "leaf", "star"]
verbs = ["found", "saw", "kept", "shared", "hid", "made", "held", "gave", "liked", "drew"]

templates = [
    "Once upon a time, {name} the {adj} {animal} lived near the {place}.",
    "{name} {verb} a {adj} {obj} by the {place}.",
    "The {adj} {animal} and {name} went to the {place} to play.",
    "Every day, {name} would walk to the {place} with a {obj}.",
    "\"Look at my {obj}!\" said {name} to the {adj} {animal}.",
    "{name} and the {animal} {verb} the {obj} and were very happy.",
    "In the {place}, a {adj} {animal} {verb} a shiny {obj}.",
    "{name} smiled because the {adj} {animal} {verb} a {obj}.",
    "Then {name} ran to the {place} to show the {animal} a {obj}.",
    "The {animal} said, \"Thank you, {name}, for the {adj} {obj}.\"",
]


def sentence():
    t = random.choice(templates)
    return t.format(
        name=random.choice(names),
        animal=random.choice(animals),
        place=random.choice(places),
        adj=random.choice(adjs),
        obj=random.choice(objs),
        verb=random.choice(verbs),
    )


def main():
    out = os.path.join(os.path.dirname(__file__), "..", "data", "sample.txt")
    out = os.path.abspath(out)
    paragraphs = []
    for _ in range(600):  # ~600 short stories
        n = random.randint(3, 6)
        paragraphs.append(" ".join(sentence() for _ in range(n)))
    text = "\n\n".join(paragraphs) + "\n"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {out}: {len(text)} chars, {len(paragraphs)} paragraphs")


if __name__ == "__main__":
    main()
