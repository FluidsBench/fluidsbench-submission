"""Offline tests for HiLiftAeroML CI preparation, not submission acceptance."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_hilift_validation as ci


class HiLiftPreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.repo = base / "checkout"
        self.runner = base / "runner temp"
        self.mirror = base / "mirror"
        for path in (self.repo, self.runner, self.mirror):
            path.mkdir()
        remote = patch.object(ci.support_install, "_remote", side_effect=AssertionError("network"))
        remote.start()
        self.addCleanup(remote.stop)

    def package(self, name, split="full", **overrides):
        path = self.repo / "submissions" / "hiliftaeroml" / name / "submission.json"
        path.parent.mkdir(parents=True)
        document = {
            "dataset_id": "hiliftaeroml",
            "schema_version": "3.0",
            "split_id": split,
            "profile_data": {"format": "fluidsbench-hiliftaeroml-native-profile-chunks-v3"},
        }
        path.write_text(json.dumps({**document, **overrides}), encoding="utf-8")
        return path

    def run_cli(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            code = ci.main(["--root", str(self.repo), "--runner-temp", str(self.runner), *args])
        self.assertEqual(code, 0)
        return output.getvalue()

    def test_no_matching_packages_no_install_or_export(self):
        with patch.object(ci.support_install, "fetch_support") as fetch:
            self.assertEqual(self.run_cli(), "")
            self.package("legacy", schema_version="2.0")
            self.package("candidate", profile_data={"format": "old"})
            self.package("other", dataset_id="another")
            self.package("no-profile", profile_data=None)
            self.assertEqual(self.run_cli(), "")
            fetch.assert_not_called()
        self.assertEqual(list(self.runner.iterdir()), [])

    def test_source_scope_and_cases_never_come_from_package(self):
        path = self.package(
            "one", source="https://example.invalid", mirror="/bad", test_case_ids=["bad"],
            prediction_scope="bad", destination="submissions",
        )
        before = path.read_bytes()
        with patch.object(ci.support_install, "fetch_support") as fetch:
            fetch.side_effect = lambda entry, view, **kwargs: (view / "profiles").mkdir()
            profiles = ci.prepare_profiles(self.repo, self.runner)
        fetch.assert_called_once()
        entry, view = fetch.call_args.args
        self.assertTrue(view.is_relative_to(self.runner))
        ids = ci.official_splits()["full"]["case_ids"]
        self.assertEqual(entry, {"split_id": "full", "prediction_scope": "surface_and_volume",
                                 "test_case_ids": ids})
        self.assertEqual(fetch.call_args.kwargs, {
            "source": "https://github.com/FluidsBench/fluidsbench-submission/releases/download/"
                      "hiliftaeroml-compact-profiles-v3",
            "data": None, "offline": False, "cases": ids, "profiles_only": True,
        })
        self.assertEqual(profiles.name, "profiles")
        self.assertTrue(profiles.is_dir())
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_offline_split_union_retains_only_profiles(self):
        self.package("first", "a")
        self.package("duplicate", "a")
        self.package("overlap", "b")
        splits = {"a": {"case_ids": ["one", "shared"]}, "b": {"case_ids": ["shared", "two"]}}

        def install(entry, view, *, data, source, cases, offline, profiles_only):
            self.assertIsNone(data)
            self.assertEqual(source, self.mirror)
            self.assertTrue(offline and profiles_only)
            self.assertEqual(entry["test_case_ids"], splits[entry["split_id"]]["case_ids"])
            # Split views can use the same metadata path for different contents.
            (view / "support.json").touch(exist_ok=False)
            (view / "profiles").mkdir(exist_ok=True)
            for case in cases:
                (view / "profiles" / case).touch(exist_ok=False)

        with (
            patch.object(ci, "official_splits", return_value=splits),
            patch.object(ci.support_install, "fetch_support", side_effect=install) as fetch,
        ):
            output = self.run_cli("--mirror", str(self.mirror), "--offline")
        self.assertEqual(fetch.call_count, 2)
        profiles = Path(output.strip())
        self.assertEqual(output, f"{profiles}\n")
        self.assertTrue(profiles.is_relative_to(self.runner))
        self.assertEqual(profiles.name, "profiles")
        self.assertEqual({p.name for p in profiles.iterdir()}, {"one", "shared", "two"})
        self.assertEqual(list(profiles.parent.iterdir()), [profiles])
        self.assertEqual(list(self.mirror.iterdir()), [])

    def test_unknown_split_or_link_fails_before_fetch(self):
        valid = self.package("valid")
        other = self.package("unknown", "../unknown")
        with patch.object(ci.support_install, "fetch_support") as fetch:
            with self.assertRaisesRegex(ci.ContractError, "split_id"):
                ci.prepare_profiles(self.repo, self.runner)
            other.unlink()
            other.symlink_to(valid)
            with self.assertRaisesRegex(ValueError, "regular file"):
                ci.prepare_profiles(self.repo, self.runner)
            fetch.assert_not_called()

    def test_rejects_input_as_scratch_space_and_missing_offline_source(self):
        self.package("one")
        link = self.runner / "link"
        link.symlink_to(self.repo, target_is_directory=True)
        with patch.object(ci.support_install, "fetch_support") as fetch:
            for temp in (link, self.repo, self.mirror):
                with self.assertRaisesRegex(ci.ContractError, "outside"):
                    ci.prepare_profiles(self.repo, temp, mirror=self.mirror, offline=True)
            with self.assertRaisesRegex(ci.ContractError, "mirror"):
                ci.prepare_profiles(self.repo, self.runner, offline=True)
            fetch.assert_not_called()

    def test_real_installer_rejects_unpinned_local_distribution(self):
        self.package("one")
        (self.mirror / "distribution.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ci.ContractError, "pinned SHA-256"):
            ci.prepare_profiles(self.repo, self.runner, mirror=self.mirror, offline=True)


class HiLiftWorkflowTests(unittest.TestCase):
    def test_preparation_precedes_normal_validation_in_each_job(self):
        workflows = ci.ROOT / ".github" / "workflows"
        validation = (workflows / "validate-submissions.yml").read_text(encoding="utf-8")
        validate, history = validation.split("  history-free-source:")
        approve = (workflows / "maintainer-validate-and-regenerate.yml").read_text(encoding="utf-8")
        self.assertLess(history.index("git archive HEAD"), history.index("prepare_hilift_validation.py"))
        self.assertIn("validate_submission.py --contributor-stage", validate)
        self.assertIn("manage_leaderboard.py approve", approve)
        for job in (validate, history, approve):
            prepare = job.index('scripts/prepare_hilift_validation.py --runner-temp "$RUNNER_TEMP"')
            export = job.index("FLUIDSBENCH_HILIFT_PROFILES=%s")
            self.assertLess(prepare, export)
            self.assertIn('"$profiles" >> "$GITHUB_ENV"', job[export:])
            self.assertLess(export, job.index("python -m pytest"))
            self.assertLess(export, job.index("manage_leaderboard.py check"))
            for flag in ("--candidate-dry-run", "--dev-intake", "--mirror", "--profile-support-release"):
                self.assertNotIn(flag, job)
