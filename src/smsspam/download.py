"""Download the training data and the two sets used to test the English model again.

No account is needed.

Usage: python -m smsspam.download
"""

import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from smsspam.config import EXTERNAL_DIR, RAW_DIR
from smsspam.external_sources import COMPILATION_FILE, INBOX_FILE
from smsspam.sources import ARABIC_FILE, HAM_FILE, SPAM_FILE


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    folder: str
    file_name: str
    # Files to extract when the download is a zip archive.
    members: tuple[str, ...] = ()


SOURCES = (
    Source(
        url="https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        sha256="1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3",
        folder=".",
        file_name="sms_spam_collection.zip",
        members=("SMSSpamCollection", "readme"),
    ),
    Source(
        url=f"https://zenodo.org/records/24934692/files/{ARABIC_FILE}?download=1",
        sha256="32cf9ca6f209c8c73e203424b3c51c91b785827af639c2a8f0537c5026b591d0",
        folder="ar",
        file_name=ARABIC_FILE,
    ),
    Source(
        url="https://repository.ortolang.fr/api/content/comere/v3.3/cmr-88milsms/"
        "cmr-88milsms-tei-v1.zip",
        sha256="762127bb35fd266c8725d92baff537b9415859ba4ff764d192e4ff92a27c6ccd",
        folder="fr",
        file_name="cmr-88milsms-tei-v1.zip",
        members=(HAM_FILE,),
    ),
    Source(
        url="https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/"
        f"a6175560b57387199871e51fbef6bc523d2516b4/dataset/{SPAM_FILE}",
        sha256="1bbd1e9e82c3ea023112207b80da268a5c4a07d2353c2b0898360ab037fa9a64",
        folder="fr",
        file_name=SPAM_FILE,
    ),
    Source(
        url="https://raw.githubusercontent.com/scottleechua/data/"
        f"ad50c348c53f738645f78ee8baa8be5082a1de91/spam-and-marketing-sms/{INBOX_FILE}",
        sha256="a3724dca065ee8ed23eb18fb6382657e2559f2b0c0364aaf9c14277af1974e32",
        folder=EXTERNAL_DIR.name,
        file_name=INBOX_FILE,
    ),
    Source(
        url=f"https://zenodo.org/records/25485809/files/{COMPILATION_FILE}?download=1",
        sha256="9f644f15c860199e16ac1235b414537766a3ee27b26593499470f9db5849367a",
        folder=EXTERNAL_DIR.name,
        file_name=COMPILATION_FILE,
    ),
)


def verify(path: Path, expected_sha256: str) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Bad checksum for {path.name}: got {actual}")


def extract_verified(
    archive: Path, target: Path, expected_sha256: str, members: tuple[str, ...]
) -> None:
    """Extract only the expected files, and only if the checksum matches."""
    verify(archive, expected_sha256)
    with zipfile.ZipFile(archive) as zipped:
        for member in members:
            zipped.extract(member, target)


def fetch(source: Source, raw_dir: Path) -> None:
    folder = raw_dir / source.folder
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / source.file_name
    urllib.request.urlretrieve(source.url, path)
    if source.members:
        extract_verified(path, folder, source.sha256, source.members)
    else:
        verify(path, source.sha256)


def main() -> None:
    for source in SOURCES:
        fetch(source, RAW_DIR)
        print(f"Saved {source.file_name} to {(RAW_DIR / source.folder).resolve()}")


if __name__ == "__main__":
    main()
