from smsspam.selection import pick_cv_config, pick_final


def config(model, representation, features, ap):
    return {"model": model, "representation": representation, "features": features, "ap_mean": ap}


def test_cv_choice_prefers_the_simpler_config_when_scores_are_close():
    rows = [
        config("naive_bayes", "both", True, 0.975),
        config("naive_bayes", "word", False, 0.968),
        config("naive_bayes", "char", False, 0.940),
    ]
    assert pick_cv_config(rows)["representation"] == "word"


def finalist(model, tp, pr_auc, representation="word"):
    return {"model": model, "representation": representation, "features": False,
            "tp": tp, "pr_auc": pr_auc}


def test_final_choice_allows_two_messages_of_slack_for_simplicity():
    rows = [finalist("linear_svm", 62, 0.97), finalist("naive_bayes", 60, 0.965)]
    assert pick_final(rows)["model"] == "naive_bayes"


def test_final_choice_keeps_the_stronger_model_beyond_the_slack():
    rows = [finalist("linear_svm", 62, 0.97), finalist("naive_bayes", 59, 0.965)]
    assert pick_final(rows)["model"] == "linear_svm"
