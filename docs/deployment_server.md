# Server Deployment Quick Start

This project can be started on the GPU server through one wrapper script. The
script wires together the base web environment, SAM2 environment, model paths,
manifest paths, storage config, and bind port.

## Start Web App With SAM2 Enabled

```bash
cd ~/code/WoundCareAI
git pull origin main

scripts/perception/segmentation/start_server.sh
```

Restart an already-running service on the same port:

```bash
scripts/perception/segmentation/start_server.sh restart
```

Check or stop the service:

```bash
scripts/perception/segmentation/start_server.sh status
scripts/perception/segmentation/start_server.sh stop
```

Defaults used by the script:

```bash
HOST=127.0.0.1
PORT=7861
BASE_CONDA_ENV=wound-base
SAM2_CONDA_ENV=wound-sam2-official
SAM2_DEVICE=cuda
SAM2_CHECKPOINT=/data/models_home/sam2/checkpoints/sam2.1_hiera_large.pt
SAM2_MODEL_CONFIG=/data/code/external/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml
MANIFEST=data/processed/segmentation/manifest_web.csv
PROMPTS_JSON=data/processed/segmentation/prompts_web.json
STORAGE_CONFIG=configs/storage.yaml
```

Override any value inline when needed:

```bash
SAM2_CHECKPOINT=/data/models_home/sam2/checkpoints/sam2.1_hiera_base_plus.pt \
SAM2_MODEL_CONFIG=/data/code/external/sam2/sam2/configs/sam2.1/sam2.1_hiera_b+.yaml \
PORT=7861 \
scripts/perception/segmentation/start_server.sh
```

The script fails early if the manifest, prompt JSON, SAM2 checkpoint, SAM2 model
config, or storage config is missing. This avoids starting a page where the
SAM2 button is disabled because the model path was forgotten.

## SSH Tunnel

If the server script uses the default `PORT=7861`, open the tunnel with:

```bash
ssh -J admin@47.250.165.189 \
  -L 7861:127.0.0.1:7861 \
  chao@112.64.45.68
```

Then browse locally:

```text
http://127.0.0.1:7861/
```

## Storage Config

Keep database credentials in the local ignored file:

```bash
cp configs/storage.local.example.yaml configs/storage.local.yaml
nano configs/storage.local.yaml
```

The app reads `configs/storage.yaml` and then automatically applies
`configs/storage.local.yaml` when present.

## Offline Interview ASR and SOP Pipeline

The Qwen3-ASR server setup, model directory layout, local preflight and four-demo
workflow are documented in [interview corpus SOP bootstrap](interview_corpus_sop_bootstrap.md#6-服务器-cli-运行顺序).
It uses a separate `wound-asr` Python 3.12 environment and stores model weights
under `/data/models_home/asr/`; the existing web application environment is not
modified.
