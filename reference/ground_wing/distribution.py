"""Download and verify the Ground-Wing case support.

The support files are on the Hugging Face dataset of the native files, under
``scoring-support/ground-wing-native-support-v1/cases/<case_id>/``. Each file
must agree with the SHA-256 and the size in the case-support index, which the
specification binds. A file that does not agree is deleted and the command
fails.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from . import contract


def _matches(path: Path, record) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == record["size_bytes"]
        and contract.sha256_file(path) == record["sha256"]
    )


def ensure_case_support(
    case_id: str,
    *,
    destination: Path,
    offline: bool = False,
    identity: contract.SourceIdentity | None = None,
) -> Path:
    """Return the verified support folder of one case. Download missing files."""

    identity = identity or contract.load_source_identity()
    case = identity.case(case_id)
    folder = Path(destination) / case_id
    missing = [name for name, record in case.support_files.items() if not _matches(folder / name, record)]
    if missing and offline:
        raise contract.GroundWingContractError(
            f"{case_id}: support files {missing} are missing or differ; run fetch-support on a connected machine"
        )
    if missing:
        if identity.support_revision is None:
            raise contract.GroundWingContractError(
                "the Ground-Wing support upload revision is not published yet; "
                "use --offline with a local copy of the support"
            )
        from huggingface_hub import hf_hub_download

        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{case_id}-", dir=folder) as temporary:
            for name in missing:
                downloaded = Path(
                    hf_hub_download(
                        identity.repository_id,
                        f"{identity.support_path_prefix}/{case_id}/{name}",
                        repo_type="dataset",
                        revision=identity.support_revision,
                        local_dir=temporary,
                    )
                )
                if not _matches(downloaded, case.support_files[name]):
                    raise contract.GroundWingContractError(f"{case_id}/{name}: the download differs from the index")
                os.replace(downloaded, folder / name)
            shutil.rmtree(Path(temporary) / ".cache", ignore_errors=True)
    # The full check also verifies the links inside case-support.json.
    contract.load_case_support(destination, case_id, expected_sha256=case.support_sha256)
    return folder
