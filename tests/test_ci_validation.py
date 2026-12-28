"""Regression checks for parallel package validation and transient truth downloads."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from reference.drivaerml import dev_profiles as profiles
from scripts import validate_submission as validator


def test_parallel_validation_preserves_error_order_and_duplicate_checks():
    with TemporaryDirectory(dir=validator.ROOT) as tmp:
        paths = [Path(tmp) / name for name in ("a.json", "b.json", "c.json")]
        paths[0].write_text("{", encoding="utf-8")
        for path in paths[1:]:
            path.write_text(json.dumps({"submission_id": "same-v1"}), encoding="utf-8")
        with patch.object(validator, "submission_files", return_value=paths):
            serial = validator.validate_many()
            parallel = validator.validate_many(workers=2)
        assert parallel == serial
        errors, totals = parallel
        assert totals == {"submissions": 3, "cases": 0, "series": 0}
        assert "cannot read submission JSON" in errors[0]
        assert any("duplicate submission_id" in error for error in errors)


def test_profile_download_retries_503_and_checks_cached_data(tmp_path):
    payload = b'{"case": 2}'
    digest = hashlib.sha256(payload).hexdigest()
    busy = HTTPError("https://example.org/", 503, "busy", {}, None)
    with patch.object(profiles.urllib.request, "urlopen", side_effect=[busy, BytesIO(payload)]) as fetch, \
         patch.object(profiles.time, "sleep") as pause:
        data = profiles.retained_json("sample.json", digest, root=tmp_path, offline=False)
        assert data == {"case": 2}
        assert fetch.call_count == 2
        pause.assert_called_once()
        assert profiles.retained_json("sample.json", digest, root=tmp_path, offline=True) == data
        (tmp_path / "sample.json").write_bytes(b"changed")
        with pytest.raises(ValueError, match="SHA-256"):
            profiles.retained_json("sample.json", digest, root=tmp_path, offline=True)
        assert fetch.call_count == 2


@pytest.mark.parametrize("code, attempts", [(404, 1), (503, 4)])
def test_profile_retry_is_bounded_and_respects_offline(tmp_path, code, attempts):
    error = HTTPError("https://example.org/", code, "error", {}, None)
    with patch.object(profiles.urllib.request, "urlopen", side_effect=error) as fetch, \
         patch.object(profiles.time, "sleep") as pause:
        with pytest.raises(ValueError, match="missing offline"):
            profiles.retained_json("missing.json", "bad", root=tmp_path, offline=True)
        fetch.assert_not_called()
        with pytest.raises(HTTPError):
            profiles.retained_json("missing.json", "bad", root=tmp_path, offline=False)
        assert fetch.call_count == attempts
        assert pause.call_count == attempts - 1
        assert not (tmp_path / "missing.json").exists()
