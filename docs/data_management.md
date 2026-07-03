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
