import pytest

from smsspam.robustness import PERTURBATIONS, TRIGGER_WORDS, perturb


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("leetspeak", "Get a FR33 pr1z3 today"),
        ("spaced_letters", "Get a F R E E p r i z e today"),
        ("added_punctuation", "Get a F.R.E.E p.r.i.z.e today"),
    ],
)
def test_only_trigger_words_are_altered(name, expected):
    assert perturb("Get a FREE prize today", PERTURBATIONS[name], TRIGGER_WORDS) == expected


def test_without_a_word_list_every_long_word_is_altered():
    altered = perturb("Get a prize", PERTURBATIONS["added_punctuation"], words=None)
    assert altered == "G.e.t a p.r.i.z.e"
