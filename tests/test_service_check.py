from conftest import write_split

from smsspam.model import load_model
from smsspam.service_check import INVENTED_NOTICES, real_notices, review_invented


def test_every_invented_notice_gets_a_result(artifact):
    results = review_invented(artifact, "fr")
    assert [row["text"] for row in results] == list(INVENTED_NOTICES["fr"])
    assert {row["result"] for row in results} <= {"spam", "ham", "unreadable"}


def test_real_notices_come_from_ham_only_and_are_scored_out_of_fold(tmp_path, model_path):
    write_split(tmp_path, "train", 6)
    found = real_notices(load_model(model_path), tmp_path, pattern="lunch|prize", n_jobs=1)
    assert len(found) == 6
    assert all("lunch" in row["text"] for row in found)


def test_long_numbers_are_hidden_in_the_report(tmp_path, model_path):
    (tmp_path / "train.csv").write_text(
        "id,label,text\n"
        + "".join(f"{n},ham,lunch {n} call 0123456789\n" for n in range(6))
        + "".join(f"{n},spam,win a prize {n}\n" for n in range(6, 12)),
        encoding="utf-8",
    )
    found = real_notices(load_model(model_path), tmp_path, pattern="lunch", n_jobs=1)
    assert found[0]["text"] == "lunch 0 call <number>"
