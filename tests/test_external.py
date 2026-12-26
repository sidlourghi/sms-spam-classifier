import pandas as pd
import pytest

from smsspam.external import (
    language_group,
    push_from_numbers,
    report,
    second_look,
    without_known_messages,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Your parcel is on the way, track it here", "english"),
        ("Bes, naka-register ka na sa promo ng Smart", "filipino"),
        ("5000 pesos 09171234567", "other"),
        ("Su paquete de Correos no pudo ser entregado, pague un cargo con tarjeta", "other"),
        ("Votre colis est en attente, merci de confirmer un paiement de 2 euros", "other"),
    ],
)
def test_messages_are_grouped_by_their_common_short_words(text, expected):
    assert language_group(text) == expected


def test_messages_already_in_the_project_and_repeats_are_removed():
    new = pd.DataFrame(
        {
            "text": [
                "Claim your free prize now, call 08001234567",
                "Your package is waiting at the depot, pay the fee today",
                "Your package is waiting at the depot, pay the fee today!",
                "Lunch with my sister tomorrow afternoon?",
            ],
            "label": ["spam", "spam", "spam", "ham"],
            "source": ["a", "a", "a", "a"],
        }
    )
    kept = without_known_messages(new, known=["claim your FREE prize now call 08009999999"])
    assert kept["text"].tolist() == [new["text"][1], new["text"][3]]


def test_report_scores_each_source_and_class_with_every_method(artifact):
    data = pd.DataFrame(
        {
            "text": ["claim your f.r.e.e prize", "win a prize", "are you home", "see you at 5"],
            "label": ["spam", "spam", "ham", "ham"],
            "source": ["one", "one", "two", "two"],
            "collection": ["both"] * 4,
            "group": ["english"] * 4,
        }
    )
    calibration = {"slope": 2.0, "intercept": 0.0}
    result = report({**artifact, "calibration": calibration, "margin": 0.0}, data)
    rows = {(r["source"], r["label"], r["method"]): r for r in result["rows"]}
    assert rows["one", "spam", "model_with_rejoin"]["messages"] == 2
    assert rows["one", "spam", "model_with_rejoin"]["flagged"] == 2
    assert rows["two", "ham", "digit_or_link_rule"]["flagged"] == 1
    assert {r["method"] for r in result["rows"]} == {
        "model",
        "model_with_rejoin",
        "keyword_rule",
        "digit_or_link_rule",
    }
    assert result["disguised_spam"]["one"]["not_disguised"]["after"] == 2
    # By collection: a source with only spam or only ham says nothing about chances.
    groups = result["chances"]["both"]["groups"]
    assert (sum(g["messages"] for g in groups), sum(g["spam"] for g in groups)) == (4, 2)


def test_second_look_counts_the_answers_of_the_app_and_the_kinds_of_message(artifact):
    data = pd.DataFrame(
        {
            "text": ["claim your free prize", "pay the fee here", "your account was debited"],
            "label": ["spam", "spam", "ham"],
            "source": ["one", "one", "two"],
            "group": ["english"] * 3,
        }
    )
    result = second_look({**artifact, "margin": 0.0}, data)
    assert sum(result["answers"]["one"].values()) == 2
    assert result["answers"]["one"]["unsure"] == 0
    kinds = {(k["source"], k["kind"]): k["messages"] for k in result["kinds"]}
    assert kinds["one", "prize or bonus"] == 1
    assert kinds["two", "account notice"] == 1


def test_push_from_numbers_is_the_share_of_spam_evidence_in_tokens_with_digits(artifact):
    result = push_from_numbers(artifact, ["win a prize", "win £100"])
    assert result["messages"] == 2
    assert 0 < result["share_of_push_from_numbers"] < 1
    assert result["flagged_without_numbers"] <= result["flagged"] == 2
    assert push_from_numbers(artifact, ["win a prize"])["share_of_push_from_numbers"] == 0
