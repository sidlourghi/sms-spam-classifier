import json

import pytest

from smsspam.external import prepare
from smsspam.external_sources import (
    COMPILATION_FILE,
    INBOX_FILE,
    exais_source,
    load_compilation,
    load_inbox,
)


def test_inbox_keeps_readable_spam_adverts_and_announcements(tmp_path):
    lines = [
        "date-received,date-read,sender,category,text",
        'd,d,x,spam,"win big\nnow"',
        "d,d,x,ads,sale today",
        "d,d,x,gov,beware of scams",
        "d,d,x,gov,<REDACTED>",
        "d,d,x,notifs,a private notice",
        "d,d,x,ads,notifs,<REDACTED>",
    ]
    (tmp_path / INBOX_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    data = load_inbox(tmp_path)
    assert data[["text", "label", "source"]].to_numpy().tolist() == [
        ["win big\nnow", "spam", "inbox_spam"],
        ["sale today", "ads", "inbox_ads"],
        ["beware of scams", "ham", "inbox_gov"],
    ]
    assert set(data["collection"]) == {"inbox"}


def test_compilation_leaves_out_the_sources_this_project_already_uses(tmp_path):
    lines = [
        '"messageID","label","objectID","dest","message","src"',
        '1,"scam","627001e1438a83d5e42455f8","","pay the fee","x"',
        '2,"ham","amo12","","known already",""',
        '3,"ham","mis12","","known already too",""',
        '4,"ham","exais5","1","see you in class","080 1234 5678"',
        '5,"ham","exais6","1","your balance is N20","GTBank"',
        '6,"ham","audr7","","your order is ready","Telia"',
    ]
    (tmp_path / COMPILATION_FILE).write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    data = load_compilation(tmp_path)
    assert data[["text", "label", "source"]].to_numpy().tolist() == [
        ["pay the fee", "spam", "gateway"],
        ["see you in class", "ham", "exais_people"],
        ["your balance is N20", "ham", "exais_services"],
        ["your order is ready", "ham", "authors_services"],
    ]


def test_preparation_counts_messages_before_and_after(tmp_path):
    inbox = ["date-received,date-read,sender,category,text"]
    inbox += ["d,d,x,spam,claim your prize at this casino today"] * 3
    other = ['"messageID","label","objectID","dest","message","src"']
    other += ['5,"ham","exais6","1","your balance at the bank is N20","GTBank"']
    (tmp_path / INBOX_FILE).write_text("\n".join(inbox), encoding="utf-8")
    (tmp_path / COMPILATION_FILE).write_text("\n".join(other), encoding="utf-8")
    data, steps = prepare(tmp_path, known=["something else entirely"])
    assert data["group"].tolist() == ["english", "english"]
    assert json.loads(json.dumps(steps)) == [
        {"source": "exais_services", "messages": 1, "distinct": 1, "english": 1},
        {"source": "inbox_spam", "messages": 3, "distinct": 1, "english": 1},
    ]


@pytest.mark.parametrize(
    ("sender", "expected"),
    [
        ("+2348012345678", "exais_people"),
        ("2.35E+12", "exais_people"),
        ("Airtel NG", "exais_services"),
        ("33550", "exais_services"),
    ],
)
def test_sender_tells_people_from_services(sender, expected):
    assert exais_source(sender) == expected
