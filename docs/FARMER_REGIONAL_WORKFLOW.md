# Farmer regional diagnosis and guidance

The farmer workflow is served by the existing FastAPI application at `/`; no separate frontend project is required.

## Regional context
- Browser geolocation requires the user's permission and a secure context (HTTPS, or localhost).
- Configure `GOOGLE_MAPS_API_KEY` as a browser-restricted key with the Maps JavaScript API enabled. Restrict allowed referrers and API usage. Never expose server-side service credentials.
- SoilGrids is queried server-side. It may be unavailable or rate-limited; the endpoint returns an error rather than fabricated soil values. SoilGrids values are modelled estimates, not a substitute for a field soil test.

## Prediction and confidence
- The classifier is the only source of class scores. Sort the model's softmax outputs and return at most three.
- Confidence below 0.90 must not trigger disease-specific treatment instructions.
- A score at or above 0.90 is eligibility for evidence-backed explanation, not proof of diagnosis or calibrated probability.
- A separate crop/leaf-vs-other detector must be trained and configured before production image gating can be claimed. Do not treat file extension, image dimensions, or an LLM response as proof that an image contains a crop leaf.

## Reviewed guidance and LLM
Set `CROP_GUIDANCE_FILE` to a JSON file with this shape:

```json
{
  "Brown Spot": {
    "summary": "Expert-reviewed disease explanation.",
    "management": ["Non-chemical management step reviewed by an agronomist."],
    "sources": [{"title": "Source title", "url": "https://official.example/source"}]
  }
}
```

Only HTTPS references are accepted. An empty or missing knowledge base fails closed and directs the farmer to an agricultural expert. Optional providers:
- `CROP_LLM_PROVIDER=gemini` and `GEMINI_API_KEY`
- `CROP_LLM_PROVIDER=openai`, `OPENAI_API_KEY`, optional `OPENAI_MODEL`

The LLM is only asked to explain supplied reviewed evidence; the evidence is still returned with the response. Provider failures fall back to the reviewed summary. Never put provider keys in dashboard JavaScript.

## Image-content gate
A dedicated crop/leaf-vs-other classifier is a separate model artifact and needs its own labelled dataset and evaluation. The existing 11-class disease checkpoint cannot safely be repurposed as an out-of-distribution detector. Until a separately evaluated detector is configured, deployment must treat content gating as unavailable and route users to an expert rather than claim the image was verified.

## Tests
Run `pytest -q`. Tests cover confidence ordering and threshold edges, invalid scores, coordinate bounds, reviewed-source filtering, missing guidance, and SoilGrids success/failure behavior.
