"""Check how the French and Arabic models treat genuine service messages.

Usage: python -m smsspam.service_check

The training data has almost no legitimate bank, delivery or code messages. The
invented notices below only show behaviour. They are not data, are never trained
on, and give no accuracy figure.
"""

import re
from pathlib import Path

from smsspam.languages import ARABIC, FRENCH
from smsspam.load import Messages, load_split, write_json
from smsspam.model import load_model, predict
from smsspam.pipelines import out_of_fold_scores

# Words typical of automatic notices about a balance, a top-up or a code.
REAL_NOTICE_PATTERN = "رصيدك|رمز التحقق|كود التحقق|تم شحن|تم الدفع|فاتورتك|حسابك"
# Possibly a phone or account number: never copied into a report.
_LONG_NUMBER = re.compile(r"\d{7,}")
INVENTED_NOTICES: dict[str, tuple[str, ...]] = {
    "fr": (
        "Votre code de confirmation est 482913. Ne le partagez avec personne.",
        "Votre colis a été livré aujourd'hui à 14h20. Merci de votre confiance.",
        "Rappel : vous avez rendez-vous chez le dentiste demain à 9h30.",
        "Votre virement de 5000 DA a bien été effectué.",
        "Votre facture d'électricité du mois de mars est disponible en agence.",
        "Votre commande est prête, vous pouvez la retirer en magasin.",
        "Votre solde est de 350 DA. Votre forfait est valable jusqu'au 12 mai.",
        "Le cabinet médical sera fermé lundi. Merci de votre compréhension.",
        "Votre dossier d'inscription a été accepté par l'université.",
        "Votre train de 18h05 partira avec 20 minutes de retard.",
    ),
    "ar": (
        "رمز التحقق الخاص بك هو 482913. لا تشاركه مع أحد.",
        "تم تسليم طلبك اليوم الساعة 14:20. شكرا لثقتكم.",
        "تذكير: لديك موعد عند طبيب الأسنان غدا الساعة 9:30.",
        "تم تحويل مبلغ 5000 دج إلى حسابك بنجاح.",
        "فاتورة الكهرباء لشهر مارس متوفرة في الوكالة.",
        "طلبك جاهز، يمكنك استلامه من المحل.",
        "رصيدك الحالي 350 دج. باقتك صالحة إلى غاية 12 ماي.",
        "العيادة مغلقة يوم الاثنين. شكرا لتفهمكم.",
        "تم قبول ملف تسجيلك في الجامعة.",
        "سيتأخر قطار الساعة 18:05 بعشرين دقيقة.",
    ),
}


def review_invented(model: dict, code: str) -> list[dict]:
    rows = []
    for text in INVENTED_NOTICES[code]:
        result = predict(model, text)
        rows.append({"text": text, "result": result.label, "score": round(result.score, 4)})
    return rows


def real_notices(model: dict, processed_dir: Path, pattern: str, n_jobs: int = -1) -> list[dict]:
    """Ham from the training split that looks automatic, scored by models that never saw it."""
    frame = load_split(processed_dir / "train.csv")
    scores = out_of_fold_scores(model["pipeline"], Messages.from_frame(frame), n_jobs)
    is_notice = (frame["label"] == "ham") & frame["text"].str.contains(pattern, regex=True)
    return [
        {
            "text": _LONG_NUMBER.sub("<number>", text),
            "result": "spam" if score >= model["threshold"] else "ham",
        }
        for text, score in zip(frame["text"][is_notice], scores[is_notice], strict=True)
    ]


def count_flagged(rows: list[dict]) -> dict:
    return {"messages": len(rows), "marked_spam": sum(row["result"] == "spam" for row in rows)}


def main() -> None:
    for language in (FRENCH, ARABIC):
        model = load_model(language.model_path)
        invented = review_invented(model, language.code)
        report = {"invented_notices": {**count_flagged(invented), "rows": invented}}
        if language is ARABIC:
            real = real_notices(model, language.processed_dir, REAL_NOTICE_PATTERN)
            report["real_notices_out_of_fold"] = {**count_flagged(real), "rows": real}
        write_json(report, language.reports_dir / "service_check.json")
        # Counts only: some Windows consoles cannot print Arabic.
        for name, result in report.items():
            print(f"{language.name}, {name}: {result['marked_spam']} of {result['messages']}")


if __name__ == "__main__":
    main()
