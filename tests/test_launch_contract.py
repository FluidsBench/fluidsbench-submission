"""Launch behavior independent of any retained participant submission or Git history."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from reference.hiliftaeroml.pilot import intake
from reference.hiliftaeroml.pilot.contracts import SCOPES, official_splits, require_native_release
from reference.hiliftaeroml.pilot.scope_validation import scope_summary
from scripts import manage_leaderboard as manager
from scripts.validate_scoring_supports import validate_specification

ROOT = Path(__file__).resolve().parents[1]


class LaunchContractTests(unittest.TestCase):
    def test_exactly_seven_owner_approved_datasets_accept_submissions(self):
        opened = set()
        for path in (ROOT / 'benchmark-specs').glob('*/submission-spec.json'):
            spec = json.loads(path.read_text())
            support = spec['scoring_support']
            self.assertIsInstance(support['submissions_open'], bool)
            if support['submissions_open']:
                opened.add(spec['dataset_id'])
                self.assertEqual(spec['status'], 'official')
                self.assertEqual(support['status'], 'official')
                self.assertTrue(support['owner_approval']['approved_by'].strip())
                self.assertEqual(validate_specification(path), [])
        self.assertEqual(opened, {
            'airfrans', 'ahmedml', 'windsorml', 'drivaerml', 'drivaernetplusplus', 'hiliftaeroml', 'ground-wing',
        })
        airfrans = json.loads((ROOT / 'benchmark-specs/airfrans/submission-spec.json').read_text())
        self.assertEqual({s['id'] for s in airfrans['splits']}, {'full', 'scarce', 'aoa_extrapolation'})

    def test_hilift_launch_is_native_v3_only_across_all_splits_and_scopes(self):
        self.assertIs(intake.intake_open(), True)
        spec = json.loads((ROOT / 'benchmark-specs/hiliftaeroml/submission-spec.json').read_text())
        definition = spec['profile_definition']
        native = 'fluidsbench-hiliftaeroml-native-profile-chunks-v3'
        self.assertEqual(definition['status'], 'official')
        self.assertEqual(definition['format'], native)
        self.assertEqual(definition['accepted_profile_formats'], [native])
        self.assertIs(definition['prior_profile_formats_accepted'], False)
        # Contributor validation resolves split IDs through the generated manifest
        # before loading the dataset spec. Both must expose the same 14 splits.
        manifest = json.loads((ROOT / 'leaderboard/manifest.json').read_text())
        dataset = next(d for d in manifest['datasets'] if d['slug'] == 'hiliftaeroml')
        self.assertEqual(dataset['profile_definition'], definition)
        splits = set(official_splits())
        self.assertEqual(len(splits), 14)
        for contract in (spec, dataset):
            self.assertCountEqual([s['id'] for s in contract['splits']], splits)
        self.assertEqual(set(SCOPES), {'surface_only', 'surface_and_volume'})
        pins = require_native_release()['support_index_sha256_map']
        for split in sorted(splits):
            for scope in SCOPES:
                with self.subTest(split=split, scope=scope):
                    pin = pins[f'{split}--{scope}']
                    self.assertEqual((pin['split_id'], pin['prediction_scope']), (split, scope))
        self.assertEqual(scope_summary('surface_only')['maximum_score'], 60)
        self.assertEqual(scope_summary('surface_and_volume')['maximum_score'], 100)

    def test_unreleased_feed_does_not_publish_approved_packages(self):
        manifest = {'data_release': {'status': 'unreleased'}, 'datasets': [{'name': 'Example'}]}
        package = ROOT / 'submissions/example/synthetic-v1/submission.json'
        with patch.object(manager, 'submission_files', return_value=[package]):
            self.assertEqual(manager.source_rows_by_dataset(manifest), {'Example': []})
        row = {'approval': {'status': 'approved'}, 'maintainer_validation': {'status': 'validated'}}
        eligibility = manager.claim_eligibility('unreleased', row)
        self.assertFalse(eligibility['academic_citation'])
        self.assertFalse(eligibility['promotion'])
        self.assertTrue(manager.claim_eligibility('official', row)['academic_citation'])
        self.assertTrue(manager.claim_eligibility('official', row)['promotion'])
        for required in row:
            incomplete = row.copy()
            del incomplete[required]
            self.assertFalse(manager.claim_eligibility('official', incomplete)['promotion'])
