# Qwen wound analysis deployment

This feature connects WoundCareAI to a Qwen OpenAI-compatible chat endpoint and
uses structured wound timeline data to generate a reviewable analysis draft.

## Runtime services

1. Start the Qwen model service.

```bash
cd ~/code/WoundCareAI
QWEN_MODEL=/data/models_home/qwen/Qwen3.6-35B-A3B \
QWEN_SERVED_MODEL_NAME=qwen-vl-wound \
LLM_CONDA_ENV=wound-qwen \
QWEN_MAX_MODEL_LEN=32768 \
QWEN_GPU_MEMORY_UTILIZATION=0.90 \
scripts/llm/start_qwen_server.sh restart
```

On the GPU server, if `/data/models_home/qwen/Qwen3.6-35B-A3B` exists, the
startup script uses it by default and serves it as `qwen-vl-wound`. Keep the
explicit environment variables above when you want the command to be fully
self-documenting.

`scripts/llm/start_qwen_server.sh` defaults to Qwen3 reasoning and tool-call
support:

- `QWEN_REASONING_PARSER=qwen3` keeps reasoning text separate from the final
  response when vLLM supports it.
- `QWEN_ENABLE_AUTO_TOOL_CHOICE=1` enables OpenAI-compatible automatic tool
  selection for future tool-augmented workflows.
- `QWEN_TOOL_CALL_PARSER=qwen3_coder` parses Qwen-style tool calls.
- `QWEN_MAX_MODEL_LEN=32768` is the stable default for current clinical report
  drafts. For long multi-visit timelines or larger tool schemas, try 64K with
  lower concurrency:

```bash
QWEN_MAX_MODEL_LEN=65536 \
QWEN_MAX_NUM_SEQS=32 \
scripts/llm/start_qwen_server.sh restart
```

If 64K fails during startup because KV/Mamba cache is insufficient, reduce
`QWEN_MAX_NUM_SEQS` to `16` or fall back to `32768`.

2. Configure the WoundCareAI app to use the Qwen endpoint.

```bash
cp configs/model.local.example.yaml configs/model.local.yaml
```

`configs/model.local.yaml` should point to the local model service:

```yaml
llm:
  provider: "qwen"
  base_url: "http://127.0.0.1:8001/v1"
  model_name: "qwen-vl-wound"
```

Environment variables can override the YAML file:

```bash
export WOUNDCARE_LLM_BASE_URL="http://127.0.0.1:8001/v1"
export WOUNDCARE_LLM_MODEL="qwen-vl-wound"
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
