# Farmer regional diagnosis and evidence-backed guidance

The regional workflow is integrated with Agrivision AI's account/session API. It does not use bearer-token headers or farmer-supplied user IDs.

## Configuration

Keep the existing session and model settings from the main feedback API:

- `CROP_SESSION_SECRET`: random secret with at least 32 characters.
- `AGRIVISION_ADMIN_USERNAME` and `AGRIVISION_ADMIN_PASSWORD`: bootstrap the first administrator.
- `CROP_MODEL_CHECKPOINT` and `CROP_CONFIG`: disease classifier checkpoint and taxonomy.

Optional regional settings:

- `GOOGLE_MAPS_API_KEY`: optional browser key restricted to the deployed site and required only to display the map. Browser geolocation requires user permission and a secure context (localhost is allowed).
- `CROP_GUIDANCE_FILE`: JSON file containing expert-reviewed disease summaries, management notes, and HTTPS source URLs. Missing or invalid evidence suppresses treatment guidance.
- Optional explanation provider: set `CROP_LLM_PROVIDER=gemini` with `GEMINI_API_KEY`, or `CROP_LLM_PROVIDER=openai` with `OPENAI_API_KEY`. The model may only explain supplied reviewed evidence; failure falls back to the reviewed summary.

Install the feedback extra to enable the optional SoilGrids HTTP lookup:

```powershell
pip install -e ".[feedback]"
```

## Workflow and safeguards

1. A signed-in farmer chooses to share browser location. Coordinates are used for a SoilGrids lookup; no location is requested automatically.
2. SoilGrids values are modelled estimates for the returned depth, not field measurements. Provider errors return an unavailable response; values are never fabricated.
3. Uploaded images pass basic quality screening for minimum dimensions, extreme brightness, and very low visible detail. This is a preliminary usability check only; it does **not** independently verify that an image contains a crop leaf and is not an out-of-distribution detector.
4. The existing EfficientNet disease classifier returns up to three ranked classes. Reviewed guidance is eligible only when the top probability is at least 0.90.
5. Guidance requires a matching knowledge-base entry with at least one HTTPS source. The optional language model cannot add treatment facts, pesticide names, or dosages.
6. Farmer corrections continue through the existing expert review workflow. Expert approval does not automatically retrain or deploy a model.

## Important limitation

The application uses one trained disease classifier and a lightweight image-quality screen. The screen can reject some unusable photos, but it cannot guarantee that the uploaded image is a sugarcane leaf or reliably detect unrelated/out-of-distribution images. Prediction results must therefore be presented as AI suggestions, not confirmed diagnoses. Expert review and evidence-backed guidance remain separate safeguards.
