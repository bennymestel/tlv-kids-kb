"""Merge questions into general topics, combining their answers.

Usage: python topics.py data/topics_home.json data/topics_rest.json

Each grouping file lists topics, each mapping qa.json question numbers to a short tag
("deep clean", or "" for the general question). Writes data/topics.json and
data/topics_review.md; qa.json is not changed.
"""
import json
import re
import sys
from pathlib import Path

QA_PATH = Path("data/qa.json")


def phone_key(phone):
    digits = re.sub(r"\D", "", phone or "")
    if digits.startswith("972"):
        digits = digits[3:]
    return digits.lstrip("0") or None


def keys(a):
    """'קלין בקליק (Clean BeClick)' also matches either half on its own."""
    found = {"p:" + p for p in [phone_key(a.get("phone"))] if p}
    if a.get("name"):
        whole, outside, inside = a["name"], *re.fullmatch(r"(.*?)\s*(?:\((.*)\))?", a["name"]).groups()
        found |= {"n:" + re.sub(r"\W", "", s.lower()) for s in (whole, outside, inside) if s}
    return found - {"n:"}


def people(qas):
    """Link answers sharing a phone or name anywhere in qa.json into one person, and give
    each person the name, phone and link from their most-recommended answers."""
    answers = [a for qa in qas for a in qa["answers"]]
    group = list(range(len(answers)))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    owner = {}
    for i, a in enumerate(answers):
        for k in keys(a):
            if k in owner:
                group[root(i)] = root(owner[k])
            else:
                owner[k] = i
    person = {id(a): root(i) for i, a in enumerate(answers)}
    known = {}
    for a in sorted(answers, key=lambda a: (a.get("count", 1), len(a.get("name") or ""))):
        info = known.setdefault(person[id(a)], {})
        for field in ("name", "phone", "link"):
            if a.get(field):
                info[field] = a[field]
    return person, known


def build_topic(topic, qas, person, known):
    items = [(a, tag, i) for i, (number, tag) in enumerate(topic["questions"].items())
             for a in qas[int(number)]["answers"]]
    groups = {}
    for a, tag, i in items:
        groups.setdefault(person[id(a)], []).append((a, tag, i))
    merged = []
    for root, members in groups.items():
        answers = [a for a, _, _ in members]
        info = known[root]
        merged.append({
            "name": info.get("name"),
            "phone": info.get("phone"),
            "link": info.get("link"),
            "count": sum(a.get("count", 1) for a in answers),
            "date": max(a["date"] for a in answers),
            "tags": list(dict.fromkeys(t for _, t, _ in members if t)),
            "asked_in": sorted({i for _, _, i in members}),
            "notes": list(dict.fromkeys(a["text"] for a in answers)),
        })
    merged.sort(key=lambda m: (m["count"], m["date"]), reverse=True)
    return {"question": topic["topic"], "category": qas[int(next(iter(topic["questions"])))]["category"],
            "asked": [qas[int(n)]["question"] for n in topic["questions"]],
            "answers": merged}


def review(topics):
    lines = []
    for t in topics:
        lines.append(f"## {t['question']}  ({len(t['answers'])} recommendations, from {len(t['asked'])} questions)\n")
        for a in t["answers"]:
            tags = f"  _for: {', '.join(a['tags'])}_" if a["tags"] else ""
            lines.append(f"- **{a['name'] or '(no name)'}** ×{a['count']}{tags}")
        lines.append("\nMerged from:\n" + "\n".join(f"  - {q}" for q in t["asked"]) + "\n")
    return "\n".join(lines)


def main():
    qas = json.loads(QA_PATH.read_text())
    grouping = [t for path in sys.argv[1:] for t in json.loads(Path(path).read_text())]
    used = [n for t in grouping for n in t["questions"]]
    dupes = {n for n in used if used.count(n) > 1}
    if dupes:
        raise SystemExit(f"Questions in more than one topic: {sorted(dupes, key=int)}")
    categories = {qas[int(n)]["category"] for n in used}
    missing = [i for i, q in enumerate(qas) if q["category"] in categories and str(i) not in used]
    if missing:
        raise SystemExit(f"Questions not in any topic: {missing}")
    person, known = people(qas)
    topics = [build_topic(t, qas, person, known) for t in grouping]
    Path("data/topics.json").write_text(json.dumps(topics, ensure_ascii=False, indent=2))
    Path("data/topics_review.md").write_text(review(topics))
    print(f"{len(used)} questions -> {len(topics)} topics")


if __name__ == "__main__":
    main()
