# Qwen wound analysis deployment

This feature connects WoundCareAI to a Qwen OpenAI-compatible chat endpoint and
uses structured wound timeline data to generate a reviewable analysis draft.

## Runtime services

1. Start the Qwen model service.

```bash
cd ~/code/WoundCareAI
QWEN_MODEL=/data/models_home/qwen/Qwen2.5-7B-Instruct \
QWEN_SERVED_MODEL_NAME=qwen-wound \
LLM_CONDA_ENV=wound-qwen \
scripts/llm/start_qwen_server.sh restart
```

2. Configure the WoundCareAI app to use the Qwen endpoint.

```bash
cp configs/model.local.example.yaml configs/model.local.yaml
```

`configs/model.local.yaml` should point to the local model service:

```yaml
llm:
  provider: "qwen"
  base_url: "http://127.0.0.1:8001/v1"
  model_name: "qwen-wound"
```

Environment variables can override the YAML file:

```bash
export WOUNDCARE_LLM_BASE_URL="http://127.0.0.1:8001/v1"
export WOUNDCARE_LLM_MODEL="qwen-wound"
```

3. Restart the WoundCareAI web service.

```bash
scripts/perception/segmentation/start_server.sh restart
```

Open `/analysis` in the web UI. If Qwen is not configured or unavailable, the
analysis endpoint returns a local rule-based fallback so the workflow can still
be checked end to end.

## Data flow

- Data management imports images named as
  `patient_id_wound_id_visit_id_image_id.ext`.
- Segmentation and quantification attach masks, calibration, and measurements to
  the same `image_id`.
- `/api/analysis/context` groups records by patient and wound in visit order.
- `/api/analysis/wound` sends the structured timeline to Qwen and renders the
  resulting clinical draft in `/analysis`.

The generated content is an assistant draft only. It must be reviewed by the
clinical team and must not be treated as diagnosis or treatment advice.
