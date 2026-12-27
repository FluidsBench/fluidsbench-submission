"""The numeric array optimization must preserve Draft 2020-12 validation."""

import math
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator

from scripts import validate_submission as v


def errors(cls, schema, data):
    return [
        (list(err.absolute_path), list(err.absolute_schema_path), err.message)
        for err in cls(schema).iter_errors(data)
    ]


@pytest.mark.parametrize("values", [
    [1, -2.3, 0, 1e200], [], [1], [1, 2, 3, 4, 5],
    [1, False, True], [0, "1"], [{}, [], None], [math.inf, math.nan], "text", None,
])
@pytest.mark.parametrize("rule", [
    {"type": "number"}, {"type": "number", "minimum": 0}, {"type": "integer"},
    {"type": ["number", "null"]}, {"$ref": "#/$defs/bounded"},
])
def test_array_errors_match_draft_2020_12(values, rule):
    schema = {
        "$defs": {"bounded": {"type": "number", "maximum": 1}},
        "type": "array", "minItems": 2, "maxItems": 4, "items": rule,
    }
    assert errors(v._ProfileValidator, schema, values) == errors(Draft202012Validator, schema, values)


def test_validator_checks_each_sample_and_keeps_profile_error_paths():
    name = "profile-chunk.schema.json"
    series = {
        "panel_id": "panel", "station_id": "station", "quantity_id": "p",
        "coordinate": [0, 0.5, 1], "prediction": [1.2, 1, 0.4],
    }
    chunk = {"schema_version": "1.0", "cases": [{"case_id": "c1", "series": [series]}]}
    assert v.schema_errors(chunk, name) == []
    series["prediction"][-1] = False
    actual = v.schema_errors(chunk, name)
    with patch.object(v, "_ProfileValidator", Draft202012Validator):
        assert actual == v.schema_errors(chunk, name)
    assert len(actual) == 1 and "prediction[2]" in actual[0]
