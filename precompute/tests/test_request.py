"""Requests round-trip between the website (web/src/compute.ts) and the notebook. The id is computed independently
in both languages, so it is pinned to fixed values here and in web/src/compute.test.ts."""

import numpy as np
import pytest

from bridgeatlas.request import decode, encode, request_id, summarize



def test_request_id_is_pinned_and_order_independent():
    assert request_id("whole_blood", ["STAT1"]) == "58d0efdbb8130bf1"
    assert request_id("liver", ["APOB", "PCSK9", "LDLR"]) == "c4bfb1c030231013"
    assert request_id("liver", ["LDLR", "APOB", "PCSK9", "LDLR"]) == request_id("liver", ["APOB", "PCSK9", "LDLR"])
    assert request_id("lung", ["STAT1"]) != request_id("whole_blood", ["STAT1"])


def test_codes_round_trip_and_bad_codes_are_explained():
    code = encode("liver", ["APOB", "PCSK9"], "Familial hypercholesterolemia")
    assert decode(code) == {"context": "liver", "genes": ["APOB", "PCSK9"], "label": "Familial hypercholesterolemia"}
    assert decode(" whole_blood: STAT1 , IRF1 ")["genes"] == ["STAT1", "IRF1"]
    for bad in ["", "hello world", encode("liver", [])]:
        with pytest.raises(ValueError):
            decode(bad)


def test_summarize_ranks_effects_above_the_noise_floor():
    symbols = [f"G{i}" for i in range(8)]
    x = np.log1p(np.arange(8, dtype=np.float32))
    rows = {0: np.array([0, 0.5, -0.9, 0.001, 0, 0, 0.2, 0], np.float16),
            1: np.array([0.3, 0, 0.1, 0, 0, -0.4, 0.2, 0], np.float16)}
    req = {"context": "c", "genes": ["G0", "G1", "G7"], "label": ""}
    r = summarize(req, symbols, "C", x, rows, noise=0.01, skipped=["G7"])
    s0 = r["sources"][0]
    assert s0["gene"] == "G0" and [j for j, _ in s0["out"]] == [2, 1, 6]  # by |effect|; 0.001 < 2x noise dropped
    assert r["within"][0][:2] == [0, 1] and len(r["within"]) == 2       # G0->G1 0.5, G1->G0 0.3
    combined = {j: (v, n) for j, v, n in r["combined"]}
    assert set(combined) == {2, 5, 6} and combined[6] == (pytest.approx(0.4, abs=1e-3), 2)
    assert r["skipped"] == ["G7"] and r["min_effect"] == 0.02
    tiny = summarize(req, symbols, "C", x, {0: np.array([0, 5e-4, 2e-3, 0, 0, 0, 0, 0], np.float16)}, 0.0, [])
    assert [j for j, _ in tiny["sources"][0]["out"]] == [2]  # a zero noise floor still drops negligible effects
