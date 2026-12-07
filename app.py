import json
import re
from datetime import date
from pathlib import Path

import streamlit as st

from search import load, search, trigrams
from sheet_log import log_feedback, log_rating, log_search

st.set_page_config(page_title="TLV Kids KB", page_icon="assets/icon.jpg")
st.title("TLV Kids Knowledge Base")
updated = Path("data/updated.txt")
if updated.exists():
    d = date.fromisoformat(updated.read_text().strip())
    st.caption(f"Includes recommendations shared up to {d.day} {d:%b %Y}")


@st.cache_resource
def get_data():
    return load()


@st.cache_resource
def get_topics():
    path = Path("data/topics.json")
    return json.loads(path.read_text()) if path.exists() else []


def names_topic(query, topic):
    words = [set(trigrams(w)) for w in topic["question"].split()]
    return any(
        len(q & w) >= 0.6 * len(q)
        for q in (set(trigrams(w)) for w in query.split() if len(w) >= 3) for w in words
    )


def as_topics(results, query):
    """Show each question's topic in its place, once, noting which of its questions matched,
    unless the query names the topic itself."""
    shown = {}
    for qa in results:
        topic = topic_of.get(qa["question"])
        if topic is None:
            shown.setdefault(qa["question"], qa)
        else:
            entry = shown.setdefault(topic["question"], {**topic, "matched": set()})
            entry["matched"].add(topic["asked"].index(qa["question"]))
    for entry in shown.values():
        if entry.get("matched") and names_topic(query, entry):
            entry["matched"] = None
    return list(shown.values())


# Only Gotcha profile URLs are shown, so a bad "link" value can't inject markdown.
PROFILE_LINK = re.compile(r"https://gotchaconnectapp\.com/worker/\d{1,9}")


def profile_link(a):
    link = a.get("link")
    return link if isinstance(link, str) and PROFILE_LINK.fullmatch(link) else None


def note(a):
    """The answer text minus the name, phone, contact card and profile link shown above it.

    'Manny (+972 52-702-9498) - he's great!' -> "he's great!"; '' if nothing is left.
    """
    text = re.sub(r"\[CONTACT:[^\]]*\]", "", a["text"]).strip()
    if link := profile_link(a):
        text = re.sub(re.escape(link) + r"(?!\d)/?(?:\?[^\s)]*)?", "", text).replace("()", "")
        text = re.sub(r"^Check out .*? on Gotcha[!:]?\s*(?:About:)?", "", text).strip()
    # Only strip them from the start, and only when followed by a separator or a number:
    # in "Noa Burg is in Yafo" or "pizza at Brooklyn on dizengoff" the name is part of the sentence.
    if a.get("name"):
        # "קלין בקליק (Clean BeClick)": the text may have either half on its own.
        names = [a["name"], *re.fullmatch(r"(.*?)\s*(?:\((.*)\))?", a["name"]).groups()]
        for name in filter(None, names):
            text = re.sub(
                r"^" + re.escape(name) + r"(?=\s*(?:$|[,(:\-–+\d]))[\s,:\-–]*",
                "", text, flags=re.IGNORECASE,
            )
    if a.get("phone"):
        text = re.sub(r"^\(?" + re.escape(a["phone"]) + r"\)?[\s,.:\-–]*", "", text)
    text = text.strip(" ,:;-–\n")
    # Leftovers like ")" from "Lima ;)" aren't worth a bullet.
    return text if re.search(r"\w", text) else ""


CATEGORY_STYLE = {
    "Food & Restaurants": ("🍽️", "orange"),
    "Bureaucracy & Services": ("📋", "blue"),
    "Shopping": ("🛍️", "violet"),
    "Home & Repairs": ("🔧", "red"),
    "Health": ("🩺", "green"),
    "Transport": ("🚗", "yellow"),
    "Kids & Education": ("🧸", "primary"),
    "Other": ("✨", "gray"),
}


def category_label(category):
    return f"{CATEGORY_STYLE.get(category, ('✨', 'gray'))[0]} {category}"


def phone_links(phone):
    """Tap-to-call link, plus a WhatsApp link for mobile numbers."""
    digits = re.sub(r"\D", "", phone)
    if phone.startswith("+"):
        intl = digits
    elif digits.startswith("0"):
        intl = "972" + digits[1:]
    elif len(digits) == 9 and digits.startswith("5"):
        intl = "972" + digits
    else:
        return f"📞 [{phone}](tel:{digits})"
    links = f"📞 [{phone}](tel:+{intl})"
    if not intl.startswith("972") or intl[3] == "5":
        links += f" · 💬 [WhatsApp](https://wa.me/{intl})"
    return links


def show_answer(a):
    parts = []
    if a.get("name"):
        # Isolate the name so a Hebrew name doesn't flip the whole line right-to-left.
        # Marks inside the bold, or names ending in ")" or "!" show literal **.
        parts.append(f"**\u2066{a['name']}\u2069**")
    if a.get("phone"):
        parts.append(phone_links(a["phone"]))
    if link := profile_link(a):
        parts.append(f"🔗 [Gotcha profile]({link})")
    if parts:
        st.markdown(" · ".join(parts))
    meta = []
    if a.get("count", 1) > 1:
        meta.append(f"👍 recommended {a['count']}×")
    if a.get("tags"):
        meta.append("for " + ", ".join(a["tags"]))
    if a.get("date"):
        meta.append(f"last mentioned {a['date']}")
    if meta:
        st.caption(" · ".join(meta))
    notes = [note({**a, "text": text}) for text in a.get("notes") or [a["text"]]]
    for text in list(dict.fromkeys(filter(None, notes)))[:2]:
        st.markdown(f"- {text}")


def show_qa(qa):
    st.markdown(f"### {qa['question']}")
    color = CATEGORY_STYLE.get(qa["category"], ("", "gray"))[1]
    st.markdown(f":{color}-badge[{category_label(qa['category'])}]")
    if len(qa.get("asked", [])) > 1:
        st.caption(f"Everyone recommended across {len(qa['asked'])} questions asked in the group")
    answers = sorted(qa["answers"], key=lambda a: -a.get("count", 1))
    matched = qa.get("matched")
    best = [a for a in answers if matched & set(a["asked_in"])] if matched else answers
    for a in best:
        show_answer(a)
    rest = [a for a in answers if a not in best]
    if rest:
        with st.expander(f"More in {qa['question']} ({len(rest)})"):
            for a in rest:
                show_answer(a)
    st.divider()


def recommendations(qa):
    return sum(a.get("count", 1) for a in qa["answers"])


index, qas = get_data()
topics = get_topics()
topic_of = {q: t for t in topics for q in t["asked"]}
# What the site lists: topics, plus the questions not merged into one.
entries = topics + [qa for qa in qas if qa["question"] not in topic_of]
categories = sorted({qa["category"] for qa in qas})


# Search and category browsing replace each other: whichever was used last wins.
def on_search():
    st.session_state.category = None


def on_category():
    st.session_state.query = ""
    st.session_state.topic = None


query = st.text_input(
    "Search", placeholder="e.g. renovation contractor", key="query", on_change=on_search
)
category = st.pills(
    "Or browse a category", categories, key="category", on_change=on_category,
    format_func=category_label,
)


def count(n):
    st.caption(f"{n} result{'s' if n != 1 else ''}")


if query.strip():
    # Search always covers every category.
    results = as_topics(search(index, qas, query, None), query)
    stripped = query.strip()
    if st.session_state.get("last_logged") != stripped:
        log_search(stripped, results)
        st.session_state.last_logged = stripped
    if not results:
        st.info(
            "No results. This may not have come up in the group yet — "
            "try different words, or ask the group directly."
        )
    else:
        count(len(results))
        st.caption("Are these results helpful?")
        st.feedback(
            "thumbs", key=f"rating_{stripped}",
            on_change=lambda q=stripped, r=results: log_rating(
                q, "up" if st.session_state[f"rating_{q}"] == 1 else "down", r
            ),
        )
    for qa in results:
        show_qa(qa)
elif category:
    in_category = sorted(
        (qa for qa in entries if qa["category"] == category), key=recommendations, reverse=True
    )
    names = [qa["question"] for qa in in_category if "asked" in qa]
    picked = st.pills("Pick a topic", names, key="topic") if names else None
    if picked:
        in_category = [qa for qa in in_category if qa["question"] == picked]
    else:
        count(len(in_category))
    for qa in in_category:
        show_qa(qa)
else:
    st.markdown(
        "Recommendations shared in the TLV kids group. "
        "Search above or pick a category."
    )
    for qa in sorted(entries, key=recommendations, reverse=True)[:5]:
        show_qa(qa)

with st.form("feedback", clear_on_submit=True):
    text = st.text_area("Suggestion, bug, or a recommendation we're missing?")
    if st.form_submit_button("Send") and text.strip():
        log_feedback(text.strip())
        st.success("Thanks!")

st.caption(
    "Want to be removed from a listing? "
    "Email [bennymestel@gmail.com](mailto:bennymestel@gmail.com)"
)
