from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from crop_adaptive.feedback.services import (
    confidence_result, evidence_for_label, explain_prediction,
    load_guidance, query_soilgrids, validate_coordinates,
)


def test_top_three_are_sorted_and_limited():
    result = confidence_result([.2, .95, .6, .1], ["A", "B", "C", "D"])
    assert [x["label"] for x in result["predictions"]] == ["B", "C", "A"]
    assert result["is_confident"] is True
    assert len(result["predictions"]) == 3


@pytest.mark.parametrize("score,expected", [(0.899999, False), (0.90, True), (0.900001, True), (0.0, False), (1.0, True)])
def test_confidence_threshold_boundary(score, expected):
    assert confidence_result([score], ["Leaf"], .90)["guidance_eligible"] is expected


@pytest.mark.parametrize("scores,labels", [([], []), ([.5], []), ([float("nan")], ["A"]), ([float("inf")], ["A"]), ([-.1], ["A"]), ([1.1], ["A"])])
def test_invalid_probabilities_rejected(scores, labels):
    with pytest.raises(ValueError):
        confidence_result(scores, labels)


def test_invalid_threshold_and_empty_label_rejected():
    with pytest.raises(ValueError):
        confidence_result([.5], ["A"], 1.1)
    with pytest.raises(ValueError):
        confidence_result([.5], [" " ])


@pytest.mark.parametrize("lat,lon", [(0, 0), (12.97, 77.59), (-90, -180), (90, 180)])
def test_valid_coordinates(lat, lon):
    assert validate_coordinates(lat, lon) == (float(lat), float(lon))


@pytest.mark.parametrize("lat,lon", [(90.01, 0), (-90.01, 0), (0, 180.1), (0, -180.1), (float("nan"), 0), (0, float("inf"))])
def test_invalid_coordinates_rejected(lat, lon):
    with pytest.raises(ValueError):
        validate_coordinates(lat, lon)


def test_guidance_requires_https_reviewed_sources(tmp_path):
    path = tmp_path / "guidance.json"
    path.write_text(json.dumps({
        "Brown Spot": {
            "summary": "Reviewed summary",
            "management": ["Remove heavily affected residue."],
            "sources": [{"title": "Trusted", "url": "https://example.org/source"}, {"title": "Unsafe", "url": "http://bad.example"}],
        }
    }), encoding="utf-8")
    knowledge = load_guidance(path)
    evidence = evidence_for_label("Brown Spot", knowledge)
    assert evidence["summary"] == "Reviewed summary"
    assert len(evidence["sources"]) == 1
    assert evidence["sources"][0]["url"].startswith("https://")


def test_missing_or_invalid_guidance_fails_closed(tmp_path):
    assert load_guidance(tmp_path / "missing.json") == {}
    path = tmp_path / "bad.json"
    path.write_text("{", encoding="utf-8")
    assert load_guidance(path) == {}


@pytest.mark.asyncio
async def test_explanation_without_evidence_does_not_invent_treatment(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    result = await explain_prediction("Brown Spot", .96, {})
    assert result["status"] == "insufficient_reviewed_evidence"
    assert result["sources"] == []
    assert "dosage" not in result["explanation"].lower()


class FakeResponse:
    def __init__(self, payload=None, error=None):
        self.payload, self.error = payload, error
    def raise_for_status(self):
        if self.error:
            raise self.error
    def json(self):
        return self.payload


class FakeClient:
    def __init__(self, response):
        self.response, self.params = response, None
    async def get(self, url, params):
        self.params = params
        return self.response


@pytest.mark.asyncio
async def test_soilgrids_parses_only_known_numeric_properties():
    payload = {"properties": {"layers": [
        {"name": "phh2o", "depths": [{"values": {"mean": 62}}]},
        {"name": "clay", "depths": [{"values": {"mean": 240}}]},
        {"name": "unknown", "depths": [{"values": {"mean": 99}}]},
        {"name": "sand", "depths": []},
    ]}}
    client = FakeClient(FakeResponse(payload))
    result = await query_soilgrids(12.97, 77.59, client=client)
    assert result["values"] == {"phh2o": 62, "clay": 240}
    assert result["latitude"] == 12.97
    assert "field soil test" in result["note"]


@pytest.mark.asyncio
async def test_soilgrids_failure_is_not_silently_replaced_with_values():
    client = FakeClient(FakeResponse(error=RuntimeError("service unavailable")))
    with pytest.raises(RuntimeError, match="soil values were not inferred"):
        await query_soilgrids(12, 77, client=client)
