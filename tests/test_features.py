import pytest

from smsspam.features import SIMPLE_FEATURES, model_texts, simple_feature_matrix


def test_model_texts_removes_corpus_placeholders_only():
    texts = model_texts(["late &lt;#&gt; min &lt;URL&gt;", "win &lt;UKP&gt;2000"])
    assert texts == ["late min", "win <UKP>2000"]


@pytest.mark.parametrize(
    ("name", "text", "expected"),
    [
        ("length", "abcd", pytest.approx(1.609, abs=0.001)),
        ("digits", "a1b22", pytest.approx(1.386, abs=0.001)),
        ("url", "go to www.win.com now", 1.0),
        ("url", "I am home.Come over", 0.0),
        ("phone", "call 0871-872-9758", 1.0),
        ("phone", "see you at 5 or 6", 0.0),
        ("currency", "win £100", 1.0),
        ("capital_ratio", "ABcd 12", 0.5),
        ("capital_ratio", "123", 0.0),
    ],
)
def test_simple_features(name, text, expected):
    assert SIMPLE_FEATURES[name](text) == expected


def test_feature_matrix_has_one_column_per_name():
    assert simple_feature_matrix(["a", "b"], ("url", "phone")).shape == (2, 2)
