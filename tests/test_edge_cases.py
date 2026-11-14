"""Edge cases: boundaries, odd types, junk input, extreme batches."""
import decimal
import math
import random
from collections import OrderedDict
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

import inference as inf
from preprocessing import FEATURES

S = inf.SAMPLE_PATIENTS
BASE = S["borderline_middle_aged"]
HARD = inf.HARD_LIMITS


def with_(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


def valid(predictor, record):
    r = predictor.predict(record)
    assert 0.0 <= r["risk_probability"] <= 1.0
    return r


def invalid(predictor, record):
    with pytest.raises(inf.InputValidationError) as exc:
        predictor.predict(record)
    return exc.value


# ------------------------------------------------------------------ boundaries
@pytest.mark.parametrize("field", inf.NUMERIC_FIELDS)
def test_hard_limits_are_inclusive_and_exclusive_just_outside(predictor, field):
    lo, hi = HARD[field]
    valid(predictor, with_(**{field: lo}))
    valid(predictor, with_(**{field: hi}))
    invalid(predictor, with_(**{field: math.nextafter(lo, -math.inf)}))
    invalid(predictor, with_(**{field: math.nextafter(hi, math.inf)}))


@pytest.mark.parametrize("field", inf.NUMERIC_FIELDS)
def test_training_range_edges_warn_only_outside(predictor, field):
    lo, hi = predictor.card["input_schema"]["training_ranges"][field]
    for edge in (lo, hi):
        assert not any(field in w for w in valid(predictor, with_(**{field: edge}))["warnings"])
    below = (lo + HARD[field][0]) / 2
    above = (hi + HARD[field][1]) / 2
    for outside in (below, above):
        assert any(field in w for w in valid(predictor, with_(**{field: outside}))["warnings"])


def test_all_corner_combinations_give_valid_probabilities(predictor):
    corners = []
    for age in (0.0, 120.0):
        for bmi in (10.0, 100.0):
            for a1c in (3.0, 15.0):
                for glu in (50, 600):
                    for ht in (0, 1):
                        corners.append(with_(age=age, bmi=bmi, HbA1c_level=a1c,
                                             blood_glucose_level=glu, hypertension=ht))
    results = predictor.predict_batch(corners)
    assert len(results) == 32 and all(0 <= r["risk_probability"] <= 1 for r in results)


# --------------------------------------------------------------- number parsing
@pytest.mark.parametrize("value", [
    52, 52.0, "52", " 52 ", "+52", "52.5", ".5", "52.", "5e1", np.float32(52), np.int64(52),
    np.float64(52.5), decimal.Decimal("52.5")])
def test_numeric_forms_accepted(predictor, value):
    valid(predictor, with_(age=value))


@pytest.mark.parametrize("value", [
    "1_0", "٣٥", "٣٥.٥", "0x10", "", " ", "nan", "NaN", "inf", "-inf", "1e999", "5,5", "52abc",
    "--5", "5 5", b"52", bytearray(b"52"), None, [], {}, (52,), 1 + 2j, True, False,
    10 ** 400, -(10 ** 400), float("nan"), float("inf"), object()])
def test_numeric_forms_rejected(predictor, value):
    err = invalid(predictor, with_(age=value))
    assert err.errors[0]["field"] == "age"


def test_equivalent_numeric_forms_give_identical_probability(predictor):
    ref = valid(predictor, with_(age=52))["risk_probability"]
    for v in (52.0, "52", " 52.0 ", np.int32(52), decimal.Decimal("52"), "5.2e1"):
        assert valid(predictor, with_(age=v))["risk_probability"] == ref


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0, True, False, "0", "1", " 1 ", np.int64(1),
                                   np.bool_(True)])
def test_binary_forms_accepted(predictor, value):
    valid(predictor, with_(hypertension=value, heart_disease=value))


@pytest.mark.parametrize("value", [None, "yes", "no", 2, -1, 0.5, [], "2", "", float("nan"),
                                   np.array([1]), "true"])
def test_binary_forms_rejected(predictor, value):
    assert invalid(predictor, with_(hypertension=value)).errors[0]["field"] == "hypertension"


# -------------------------------------------------------------------- categories
@pytest.mark.parametrize("value", [" male ", "MALE", "Male", "mALe"])
def test_gender_normalization(predictor, value):
    assert valid(predictor, with_(gender=value))["risk_probability"] == \
           valid(predictor, with_(gender="Male"))["risk_probability"]


@pytest.mark.parametrize("value", ["M", "Other", "other", "", None, 0, ["Male"], "Mal e",
                                   "Female/Male"])
def test_gender_rejected(predictor, value):
    assert invalid(predictor, with_(gender=value)).errors[0]["field"] == "gender"


@pytest.mark.parametrize("value", ["No_Info", "no info", "NO INFO", "not_current", "Not Current",
                                   "NEVER", " former "])
def test_smoking_normalization(predictor, value):
    valid(predictor, with_(smoking_history=value))


@pytest.mark.parametrize("value", ["vape", "never smoked", "", None, 3, "No  Info"])
def test_smoking_rejected(predictor, value):
    assert invalid(predictor, with_(smoking_history=value)).errors[0]["field"] == "smoking_history"


@pytest.mark.parametrize("payload", [
    "<script>alert(1)</script>", "'; DROP TABLE patients;--", "Male\x00", "${jndi:ldap://x/a}",
    "../../etc/passwd", "{{7*7}}", "Ma‮le", "\U0001F600"])
def test_hostile_strings_are_rejected_cleanly(predictor, payload):
    err = invalid(predictor, with_(gender=payload, smoking_history=payload))
    assert {e["field"] for e in err.errors} == {"gender", "smoking_history"}


def test_error_message_never_echoes_huge_input(predictor):
    err = invalid(predictor, with_(gender="A" * 1_000_000))
    assert all(len(e["message"]) < 300 for e in err.errors)


# -------------------------------------------------------------------- structures
def test_key_order_and_mapping_types_do_not_matter(predictor):
    ref = valid(predictor, BASE)["risk_probability"]
    shuffled = dict(reversed(list(BASE.items())))
    assert valid(predictor, shuffled)["risk_probability"] == ref
    assert valid(predictor, OrderedDict(BASE))["risk_probability"] == ref
    assert valid(predictor, MappingProxyType(BASE))["risk_probability"] == ref
    assert valid(predictor, pd.Series(BASE).to_dict())["risk_probability"] == ref


@pytest.mark.parametrize("bad", [None, "text", 5, [1, 2], (1, 2), pd.Series(BASE), {1, 2}])
def test_non_mapping_records_rejected(predictor, bad):
    assert invalid(predictor, bad).errors[0]["field"] == "<record>"


def test_case_variants_of_field_names_are_not_silently_accepted(predictor):
    err = invalid(predictor, {**{k: v for k, v in BASE.items() if k != "age"}, "Age": 50})
    fields = {e["field"]: e["message"] for e in err.errors}
    assert "required" in fields["age"] and "unexpected" in fields["Age"]


# ---------------------------------------------------------------------- batches
def test_batch_sizes_and_input_types(predictor):
    assert len(predictor.predict_batch([BASE])) == 1
    assert len(predictor.predict_batch(tuple([BASE] * 10))) == 10
    assert len(predictor.predict_batch(BASE for _ in range(7))) == 7
    assert len(predictor.predict_batch([BASE] * 5000)) == 5000


def test_batch_reports_every_bad_row(predictor):
    rows = [BASE, with_(age=-1), BASE, with_(gender="X", bmi="y"), BASE]
    with pytest.raises(inf.InputValidationError) as exc:
        predictor.predict_batch(rows)
    assert {e["field"] for e in exc.value.errors} == {"[1].age", "[3].gender", "[3].bmi"}


def test_empty_batch_rejected(predictor):
    with pytest.raises(inf.InputValidationError):
        predictor.predict_batch([])


# ------------------------------------------------------------------------- fuzz
JUNK = [None, "", " ", "abc", [], {}, (1,), b"1", bytearray(b"1"), 1e999, -1e999, float("nan"),
        10 ** 400, -(10 ** 400), 2 ** 70, object(), 1 + 2j, "٣٥", "1_0", True, False, "NaN",
        "<b>x</b>", "\x00", "é" * 1000, np.array([1, 2]), np.nan, pd.NA]


@pytest.mark.parametrize("field", FEATURES)
def test_junk_values_raise_only_validation_errors(predictor, field):
    for junk in JUNK:
        try:
            r = predictor.predict(with_(**{field: junk}))
            assert 0 <= r["risk_probability"] <= 1
        except inf.InputValidationError:
            pass  # any other exception type fails the test


def test_random_mixed_junk_never_crashes(predictor):
    rng = random.Random(7)
    for _ in range(600):
        rec = dict(BASE)
        for field in rng.sample(FEATURES, rng.randint(1, 4)):
            rec[field] = rng.choice(JUNK)
        try:
            assert 0 <= predictor.predict(rec)["risk_probability"] <= 1
        except inf.InputValidationError:
            pass


def test_random_valid_records_are_well_behaved(predictor):
    rng = random.Random(11)
    records = [{
        "gender": rng.choice(inf.GENDERS), "age": rng.uniform(0, 120),
        "hypertension": rng.randint(0, 1), "heart_disease": rng.randint(0, 1),
        "smoking_history": rng.choice(inf.SMOKING_CATEGORIES), "bmi": rng.uniform(10, 100),
        "HbA1c_level": rng.uniform(3, 15), "blood_glucose_level": rng.uniform(50, 600),
    } for _ in range(2000)]
    first = predictor.predict_batch(records)
    second = predictor.predict_batch(records)
    assert first == second
    assert all(0 <= r["risk_probability"] <= 1 and not math.isnan(r["risk_probability"])
               for r in first)
    for rec, res in zip(records[:100], first[:100]):
        assert predictor.predict(rec)["risk_probability"] == res["risk_probability"]
