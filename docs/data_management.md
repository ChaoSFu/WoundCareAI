# Data Management

The data management page centralizes image upload and dataset bookkeeping. Image
filenames are treated as structured metadata, so uploads can be linked directly
to patients, wounds, visits, and longitudinal analysis.

## Required Filename Format

```text
{patient_id}_{wound_id}_{visit_id}_{image_id}.{image_type}
```

Example:

```text
P0001_W01_V2026040201_I01.jpg
```

Fields:

- `patient_id`: anonymized patient code, for example `P0001`.
- `wound_id`: wound code under the same patient, for example `W01`.
- `visit_id`: visit code as `VYYYYMMDDXX`, where `XX` is the same-day visit
  sequence.
- `image_id`: image code within the visit, for example `I01`.

## Storage Mapping

On upload, the app parses the filename and writes:

- Manifest `patient_id`: parsed `patient_id`.
- Manifest `visit_id`: parsed `visit_id`.
- Manifest `image_id`: full filename stem, for example
  `P0001_W01_V2026040201_I01`, to keep image records globally unique.
- Manifest `notes`: structured metadata including `wound_id`,
  `image_local_id`, `visit_date`, `visit_sequence`, and source filename.
- PostgreSQL `wounds`: resolved from `patient_id + wound_id`.
- PostgreSQL `visits`: resolved from `patient_id + visit_id`.
- PostgreSQL `wound_images`: one uploaded image record linked to patient, wound,
  and visit.

Measurements produced later by segmentation refinement, ruler calibration, and
quantification attach back to the same `wound_images` row. This enables
longitudinal queries by patient, wound, and visit date.

Color-region analysis also attaches to the same image row after a refined mask
and calibration are available. It stores black, red, yellow, and other-region
areas/ratios inside the wound mask using the RYB wound-bed color classification:
red is usually associated with active perfused tissue such as granulation or
new epithelium, yellow with slough/fibrin/exudate or possible inflammatory
burden, and black with necrosis or dry eschar that requires blood-supply review.
These fields support longitudinal tissue-color comparison and clinician review;
they are not standalone diagnoses.

## Annotation Readiness

For downstream training, the project treats different artifacts as different
levels of supervision:

- Original image: required input, stored as a relative path in the manifest and
  database `storage_uri`.
- Prompt: box/positive/negative points used to reproduce prompt-based
  pre-annotation and compare model behavior.
- SAM2 mask: model-assisted candidate only. It is useful for QA and active
  learning, but should not be used as ground truth unless a clinician has
  reviewed it.
- Refined mask: human-confirmed wound boundary. This is the primary segmentation
  training label.
- Calibration and measurement: required for wound area, perimeter, length, and
  width trend analysis.
- Tissue color analysis: RYB black/red/yellow/other region area and ratio
  computed inside the refined wound mask. The first implementation is an
  auditable image-color classifier, not a clinical diagnosis; it can later be
  replaced or calibrated with clinician-reviewed labels.
- LLM report review: original model output plus clinician correction. This is
  the preferred supervised signal for later report-model fine-tuning.

Run the dataset audit before starting a training export:

```bash
python scripts/perception/segmentation/audit_annotation_dataset.py \
  --manifest data/processed/segmentation/manifest_web.csv \
  --prompts-json data/processed/segmentation/prompts_web.json \
  --output-json data/processed/reports/annotation_audit.json \
  --output-csv data/processed/reports/annotation_audit.csv
```

Key readiness fields:

- `segmentation_train_ready`: image exists, human-refined mask exists, and the
  row has a patient-level split.
- `quantification_ready`: image, refined mask, calibration, and measurement are
  all available.
- `tissue_color_ready`: quantification is ready and color-region analysis has
  been saved.
- `llm_review_ready`: at least one saved clinician review exists for the
  patient/wound pair.

When splitting data, split by `patient_id`, not by image, to avoid leaking the
same patient's wound across train/validation/test sets.

## Recommended Dataset Layout

Keep raw clinical assets and generated supervision separated:

```text
data/processed/segmentation/imported_images/
data/processed/segmentation/prompts_web.json
data/processed/segmentation/preannotations/sam2_prompted/
data/processed/segmentation/refined_masks_web/
data/processed/segmentation/refined_polygons_web/
data/processed/quantification/calibrations/
data/processed/quantification/measurements/
data/processed/quantification/tissue_color_analysis/
data/processed/quantification/tissue_color_overlays/
data/processed/quantification/llm_report_reviews/
data/processed/datasets/segmentation/{version}/
data/processed/datasets/llm_reviews/{version}/
```

The final exported training manifests should include relative `image_uri` and
`mask_uri` paths plus `patient_id`, `wound_id`, `visit_id`, `split`,
`label_source`, and `label_version`. Keeping these fields explicit makes it easy
to train segmentation models, evaluate SAM2 candidates, and later fine-tune
LLM/VLM report models without changing the clinical workflow.
