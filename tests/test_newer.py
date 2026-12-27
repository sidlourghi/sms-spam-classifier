import pandas as pd

from smsspam.newer import origin, split_newer, training_messages


def frame(rows):
    return pd.DataFrame(rows, columns=["text", "label", "source", "group"])


def test_origin_joins_the_two_kinds_of_nigerian_messages():
    assert [origin(s) for s in ("exais_people", "exais_services", "gateway", "inbox_spam")] == [
        "exais",
        "exais",
        "gateway",
        "inbox",
    ]


def test_adverts_other_languages_and_messages_with_marks_of_their_source_are_left_out():
    data = frame(
        [
            ["your parcel is here", "spam", "gateway", "english"],
            ["sale today at the shop", "ads", "inbox_ads", "english"],
            ["ang parcel mo", "spam", "inbox_spam", "filipino"],
            ["visit [email\u00a0protected] for the prize", "spam", "gateway", "english"],
            ["your p***word is old", "spam", "gateway", "english"],
            ["acct XXXX12 was debited", "ham", "exais_services", "english"],
            ["see you there xxx", "ham", "exais_people", "english"],
        ]
    )
    kept = training_messages(data)
    assert kept["text"].tolist() == ["your parcel is here", "see you there xxx"]
    assert kept["origin"].tolist() == ["gateway", "exais"]


def test_split_keeps_the_share_of_each_source_and_no_message_twice():
    data = frame([[f"message {i}", "spam", "gateway", "english"] for i in range(100)])
    more = frame([[f"note {i}", "ham", "exais_people", "english"] for i in range(200)])
    train, val = split_newer(pd.concat([data, more], ignore_index=True))
    assert val["source"].value_counts().to_dict() == {"exais_people": 30, "gateway": 15}
    assert not set(train["text"]) & set(val["text"])
    assert len(train) + len(val) == 300
