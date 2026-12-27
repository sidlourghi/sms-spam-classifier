import numpy as np
import pandas as pd
import pytest

from smsspam.features import digits_as_zero
from smsspam.load import Messages
from smsspam.retrain import (
    CLEANERS,
    adoption_checks,
    choose_variant,
    fit,
    held_out,
    unseen_pairs,
    with_random_parts,
)

SPAM = ["win a free prize now", "claim your prize today", "free entry, claim now"]
HAM = ["see you at lunch today", "are you home now", "call me when you are home"]


def old_messages():
    return Messages(SPAM * 4 + HAM * 4, np.array([1] * 12 + [0] * 12))


def shares(**changes):
    base = {"inbox_spam": 0.7, "gateway": 0.7, "exais_people": 0.03}
    return {**base, "exais_services": 0.2, "authors_services": 0.3, **changes}


CURRENT = shares(inbox_spam=0.55, gateway=0.56, exais_services=0.4, authors_services=0.8)
OLD_VALIDATION = {"precision": 0.99, "tp": 61}


def test_digits_are_read_as_zero():
    assert digits_as_zero(["Pay £45.20 to 07700"]) == ["Pay £00.00 to 00000"]


def test_fit_learns_from_the_added_messages():
    extra = pd.DataFrame({"text": ["your parcel fee is due"] * 4, "label": ["spam"] * 4})
    model = fit(old_messages(), old_messages(), extra, extra, CLEANERS["newer"])
    assert model["pipeline"].decision_function(["parcel fee due"])[0] >= model["threshold"]


def test_a_held_out_origin_is_scored_by_a_model_that_never_saw_it(monkeypatch):
    seen = {}

    def fake_fit(train, val, extra_train, extra_val, clean):
        seen[len(seen)] = set(extra_train["origin"]) | set(extra_val["origin"])
        return fit(train, val, extra_train, extra_val, clean)

    monkeypatch.setattr("smsspam.retrain.fit", fake_fit)
    rows = [
        ["your parcel fee is due", "spam", "gateway", "gateway"],
        ["your account is locked", "spam", "inbox_spam", "inbox"],
        ["your balance is low", "ham", "exais_services", "exais"],
    ] * 4
    data = pd.DataFrame(rows, columns=["text", "label", "source", "origin"])
    result = held_out(old_messages(), old_messages(), data, data, CLEANERS["newer"])
    assert sorted(result) == ["exais_services", "gateway", "inbox_spam"]
    assert result["gateway"]["messages"] == 8
    assert [len(origins) for origins in seen.values()] == [2, 2, 2]
    assert "exais" not in seen[0]


def test_random_parts_give_every_source_to_every_part():
    data = pd.DataFrame({"source": ["gateway"] * 40 + ["exais_people"] * 20})
    parts = with_random_parts(data)
    assert parts.groupby("source")["random_part"].value_counts().tolist() == [5] * 4 + [10] * 4


def test_unseen_pairs_measure_separation_between_two_origins_left_out(artifact):
    rows = [
        ["your parcel fee is due", "spam", "gateway", "gateway"],
        ["your account is locked", "spam", "inbox_spam", "inbox"],
        ["your balance is low", "ham", "exais_services", "exais"],
        ["your order is ready", "ham", "authors_services", "authors"],
    ] * 4
    data = pd.DataFrame(rows, columns=["text", "label", "source", "origin"])
    pairs = unseen_pairs(old_messages(), old_messages(), data, data, artifact)
    assert len(pairs) == 4
    assert all(0 <= pair[name] <= 1 for pair in pairs for name in ("current", "newer"))


def test_all_rules_pass_for_a_clear_improvement():
    assert all(adoption_checks(shares(), CURRENT, OLD_VALIDATION).values())


@pytest.mark.parametrize(
    ("new", "old_validation", "failed"),
    [
        (shares(gateway=0.56), OLD_VALIDATION, "more_spam_caught_on_both"),
        (shares(authors_services=0.81), OLD_VALIDATION, "fewer_service_false_alarms"),
        (shares(exais_people=0.06), OLD_VALIDATION, "personal_messages_safe"),
        (shares(), {"precision": 0.99, "tp": 59}, "old_validation_kept"),
        (shares(), {"precision": 0.97, "tp": 62}, "old_validation_kept"),
    ],
)
def test_each_rule_can_stop_the_change(new, old_validation, failed):
    checks = adoption_checks(new, CURRENT, old_validation)
    assert [name for name, passed in checks.items() if not passed] == [failed]


def test_service_false_alarms_must_fall_on_the_two_together():
    same = shares(exais_services=0.4, authors_services=0.8)
    assert not adoption_checks(same, CURRENT, OLD_VALIDATION)["fewer_service_false_alarms"]


def test_the_simpler_variant_wins_unless_the_other_is_clearly_better():
    passed, stopped = {"a": True}, {"a": False}
    close = {"newer": shares(), "newer_digits": shares(gateway=0.73)}
    clear = {"newer": shares(), "newer_digits": shares(gateway=0.76)}
    both = {"newer": passed, "newer_digits": passed}
    assert choose_variant(close, both) == "newer"
    assert choose_variant(clear, both) == "newer_digits"
    assert choose_variant(close, {"newer": stopped, "newer_digits": passed}) == "newer_digits"
    assert choose_variant(clear, {"newer": stopped, "newer_digits": stopped}) is None
