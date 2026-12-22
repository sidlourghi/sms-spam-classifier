"""Download the UCI SMS Spam Collection. No account is needed.

Usage: python -m smsspam.download
"""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

from smsspam.config import RAW_DIR

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
MEMBERS = ("SMSSpamCollection", "readme")


def extract_verified(archive: Path, target: Path, expected_sha256: str) -> None:
    """Extract only the expected files, and only if the checksum matches."""
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Bad checksum for {archive.name}: got {actual}")
    with zipfile.ZipFile(archive) as zipped:
        for member in MEMBERS:
            zipped.extract(member, target)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive = RAW_DIR / "sms_spam_collection.zip"
    urllib.request.urlretrieve(URL, archive)
    extract_verified(archive, RAW_DIR, SHA256)
    print(f"Saved dataset to {RAW_DIR}")


if __name__ == "__main__":
    main()
