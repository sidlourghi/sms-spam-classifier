from smsspam.clean import clean_text, dedup_key


def test_clean_text_unescapes_html_and_collapses_whitespace():
    assert clean_text("  Tom &amp;  Jerry &lt;#&gt; \t ok ") == "Tom & Jerry <#> ok"


def test_clean_text_keeps_case_digits_and_punctuation():
    assert clean_text("WIN £100 NOW!!!") == "WIN £100 NOW!!!"


def test_dedup_key_ignores_case_punctuation_and_digit_values():
    assert dedup_key("Call 0871-872 NOW!") == dedup_key("call 0906 123, now")


def test_dedup_key_of_symbol_only_messages_stays_distinct():
    assert dedup_key(":)") != dedup_key(":(")


def test_clean_text_repairs_windows_1252_punctuation():
    assert clean_text("I\x92m here \x96 ok") == "I\u2019m here \u2013 ok"
