"""Classify one message with the saved models.

Usage: python -m smsspam.predict "your message" [--language auto|en|fr|ar|darija]
"""

import argparse
import io
import sys

from smsspam import config
from smsspam.languages import LANGUAGES
from smsspam.review import AUTO, load_reviewer, notices


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an SMS message.")
    parser.add_argument("message")
    parser.add_argument("--language", choices=[AUTO, *LANGUAGES], default=AUTO)
    arguments = parser.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    try:
        reviewer = load_reviewer(config.MODELS_DIR)
        language, result = reviewer.explain(arguments.message, arguments.language)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    print(f"language: {language}")
    print(f"label: {result.label}")
    if result.label != "unreadable":
        print(f"spam score: {result.score:.3f} (spam if at least {result.threshold:.3f})")
        if result.chance is not None:
            print(f"chance of spam: {result.chance:.0%}")
        print("strongest words (+ towards spam, - towards ham):")
    for word, value in result.words[:8]:
        print(f"  {value:+.3f}  {word}")
    for notice in notices({language}):
        print(f"note: {notice}")


if __name__ == "__main__":
    main()
