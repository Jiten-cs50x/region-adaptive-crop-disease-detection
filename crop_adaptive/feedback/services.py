"""Optional regional context and evidence-gated farmer guidance services.

No external provider is allowed to invent soil measurements or treatment facts.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

CONFIDENCE_THRESHOLD = 0.90
SOILGRIDS_URL = "https://rest.isric.org/soilgrids/v2.0/properties/query"
SOIL_PROPERTIES = ("phh2o", "soc", "nitrogen", "clay", "sand", "silt", "cec", "bdod")


def confidence_result(probabilities: list[float], labels: list[str], threshold: float = CONFIDENCE_THRESHOLD) -> dict[str, Any]:
    if len(probabilities) != len(labels) or not labels:
        raise ValueError("probabilities and labels must have the same non-zero length")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    pairs = []
    for label, score in zip(labels, probabilities):
        if not isinstance(label, str) or not label.strip():
            raise ValueError("class labels must be non-empty strings")
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("probabilities must be finite values between 0 and 1")
        pairs.append({"label": label, "confidence": score})
    pairs.sort(key=lambda item: item["confidence"], reverse=True)
    top = pairs[:3]
    confident = bool(top and top[0]["confidence"] >= threshold)
    return {
        "predictions": top,
        "confidence_threshold": threshold,
        "is_confident": confident,
        "guidance_eligible": confident,
        "message": (
            "The model is not sufficiently confident. Retake the image in good lighting, "
            "focus on the affected leaf, try another angle, or request expert review."
            if not confident else
            "The model is confident enough to show evidence-backed guidance. This is not a confirmed diagnosis."
        ),
    }


def validate_coordinates(latitude: float, longitude: float) -> tuple[float, float]:
    lat, lon = float(latitude), float(longitude)
    if not math.isfinite(lat) or not math.isfinite(lon):
        raise ValueError("coordinates must be finite numbers")
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError("coordinates are outside valid latitude/longitude ranges")
    return lat, lon


def load_guidance(knowledge_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(knowledge_path or os.getenv("CROP_GUIDANCE_FILE", ""))
    if not str(path) or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def evidence_for_label(label: str, knowledge: dict[str, Any]) -> dict[str, Any] | None:
    entry = knowledge.get(label)
    if not isinstance(entry, dict):
        return None
    sources = entry.get("sources", [])
    safe_sources = []
    for source in sources if isinstance(sources, list) else []:
        if not isinstance(source, dict):
            continue
        url = source.get("url", "")
        if isinstance(url, str) and url.startswith("https://") and source.get("title"):
            safe_sources.append({"title": str(source["title"]), "url": url})
    if not safe_sources:
        return None
    return {
        "summary": str(entry.get("summary", "")),
        "management": [str(x) for x in entry.get("management", []) if isinstance(x, str)],
        "sources": safe_sources,
    }


async def query_soilgrids(latitude: float, longitude: float, client=None) -> dict[str, Any]:
    lat, lon = validate_coordinates(latitude, longitude)
    params = {"lat": lat, "lon": lon, "property": list(SOIL_PROPERTIES), "value": ["mean"], "depth": ["0-5cm"]}
    owns_client = client is None
    if owns_client:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("Install the feedback extra to enable SoilGrids") from exc
        client = httpx.AsyncClient(timeout=12.0)
    try:
        response = await client.get(SOILGRIDS_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        raise RuntimeError("SoilGrids is unavailable; soil values were not inferred.") from exc
    finally:
        if owns_client:
            await client.aclose()
    layers = payload.get("properties", {}).get("layers", []) if isinstance(payload, dict) else []
    values = {}
    for layer in layers:
        name = layer.get("name")
        if name not in SOIL_PROPERTIES:
            continue
        depths = layer.get("depths", [])
        if not depths:
            continue
        mean = depths[0].get("values", {}).get("mean")
        if isinstance(mean, (int, float)) and math.isfinite(mean):
            values[name] = mean
    return {
        "provider": "ISRIC SoilGrids",
        "latitude": lat,
        "longitude": lon,
        "depth": "0-5cm",
        "values": values,
        "note": "Modelled soil estimates, not a field soil test. Missing properties remain unavailable.",
    }


async def explain_prediction(label: str, confidence: float, knowledge: dict[str, Any], provider: str | None = None) -> dict[str, Any]:
    evidence = evidence_for_label(label, knowledge)
    if not evidence:
        return {
            "status": "insufficient_reviewed_evidence",
            "label": label,
            "confidence": confidence,
            "explanation": "No reviewed, disease-specific management sources are configured. Please contact a local agricultural extension officer or qualified plant pathologist.",
            "sources": [],
        }
    provider = (provider or os.getenv("CROP_LLM_PROVIDER", "none")).lower()
    api_key = os.getenv("GEMINI_API_KEY") if provider == "gemini" else os.getenv("OPENAI_API_KEY") if provider == "openai" else None
    explanation = evidence["summary"]
    if provider in {"gemini", "openai"} and api_key:
        try:
            import httpx
            prompt = (
                "Explain this classifier output to a farmer in plain language. Do not diagnose from the image, "
                "change the label, add treatment facts, pesticide names, or dosages. Use only this reviewed evidence. "
                f"Class: {label}; confidence: {confidence:.4f}; evidence: {json.dumps(evidence, ensure_ascii=False)}"
            )
            async with httpx.AsyncClient(timeout=20.0) as client:
                if provider == "gemini":
                    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
                    result = await client.post(url, params={"key": api_key}, json={"contents": [{"parts": [{"text": prompt}]}]})
                    result.raise_for_status()
                    explanation = result.json()["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    result = await client.post(
                        "https://api.openai.com/v1/responses",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={"model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), "input": prompt},
                    )
                    result.raise_for_status()
                    data = result.json()
                    explanation = data.get("output_text") or evidence["summary"]
        except Exception:
            explanation = evidence["summary"]
            provider = "reviewed-knowledge-fallback"
    return {
        "status": "evidence_backed",
        "label": label,
        "confidence": confidence,
        "explanation": explanation,
        "management": evidence["management"],
        "sources": evidence["sources"],
        "provider": provider if provider in {"gemini", "openai"} and api_key else "reviewed-knowledge-base",
        "disclaimer": "Follow current local agricultural guidance and product labels. Seek expert confirmation when symptoms differ.",
    }
