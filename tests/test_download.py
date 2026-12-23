import zipfile

import pytest

from smsspam.download import extract_verified

EMPTY_SHA = "0" * 64


def test_wrong_checksum_is_rejected_before_extracting(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("SMSSpamCollection", "ham\thi\n")
    with pytest.raises(ValueError, match="checksum"):
        extract_verified(archive, tmp_path / "out", EMPTY_SHA, ("SMSSpamCollection",))
    assert not (tmp_path / "out").exists()
