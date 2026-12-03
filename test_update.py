"""Tests for update.merge_answers with Gotcha listings (count 0, no date, no phone).

Run from the repo root: python test_update.py (or pytest). No API key or network needed.
"""
import copy

from build import Answer
from update import merge_answers

LISTING = {
    "text": "Listed on Gotcha: handyman. Services: furniture assembly.",
    "name": "יהונתן אלקובי (Yonatan Elkobi)", "phone": None,
    "link": "https://gotchaconnectapp.com/worker/11", "count": 0, "date": None,
}
GROUP = {"text": "Eddie Mover, +972 54-554-9909", "name": "Eddie Mover",
         "phone": "+972 54-554-9909", "count": 2, "date": "2025-05-01"}


def merge(existing, **mention):
    answers = copy.deepcopy(existing)
    added_increased = merge_answers(answers, [Answer(date="2026-11-02", **mention)])
    return answers, added_increased


def test_group_mention_turns_listing_into_group_answer():
    answers, result = merge([LISTING], text="Yonatan Elkobi 054-111-2222, fixed our door fast",
                            name="Yonatan Elkobi", phone="054-111-2222")
    assert result == (0, 1)
    [a] = answers
    assert a["text"] == "Yonatan Elkobi 054-111-2222, fixed our door fast"
    assert (a["phone"], a["count"], a["date"]) == ("054-111-2222", 1, "2026-11-02")
    assert (a["name"], a["link"]) == (LISTING["name"], LISTING["link"])


def test_either_half_of_a_listing_name_matches():
    for name in ["יהונתן אלקובי", "yonatan elkobi ", "יהונתן אלקובי (Yonatan Elkobi)"]:
        _, result = merge([LISTING], text="great", name=name)
        assert result == (0, 1), name


def test_profile_url_matches_whatever_the_name():
    _, result = merge([LISTING], text="Yoni was great https://gotchaconnectapp.com/worker/11",
                      name="Yoni")
    assert result == (0, 1)
    answers, result = merge([LISTING], text="Yoni was great https://gotchaconnectapp.com/worker/111",
                            name="Yoni")
    assert result == (1, 0) and len(answers) == 2


def test_group_answer_merge_unchanged():
    answers, result = merge([GROUP], text="Eddie again, so good", name="eddie mover ")
    assert result == (0, 1)
    [a] = answers
    assert (a["text"], a["count"], a["date"]) == (GROUP["text"], 3, "2026-11-02")


def test_group_answer_names_still_match_exactly():
    # Only listings match on half a name; a group answer needs the whole name, as before.
    _, result = merge([dict(GROUP, name="Ari Notary (Droyanov)")], text="Droyanov", name="Droyanov")
    assert result == (1, 0)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} tests passed")
