# WoundCareAI Clinical Storage

This project keeps image-like artifacts on disk/object storage and stores only
relative `storage_uri` values in PostgreSQL. The absolute prefix is runtime
configuration, not database data.

## Minimal Migration Mode

The current CSV/JSON workflow remains the source of compatibility:

- `manifest_web.csv` still lists images.
- prompt JSON, refined masks, calibration JSON, and measurement JSON continue to
  be written for backward compatibility.
- When `--database-url` is configured, the web service additionally syncs these
  events into PostgreSQL.

If PostgreSQL sync fails after startup, the file-backed workflow continues and
the server logs a warning.

## Runtime Configuration

Use a local config file on the server:

```bash
cp configs/storage.local.example.yaml configs/storage.local.yaml
nano configs/storage.local.yaml
```

Example `configs/storage.local.yaml`:

```yaml
storage:
  root: /data/code/WoundCareAI

database:
  url: postgresql://woundcare:change-me@127.0.0.1:5432/woundcareai
```

`configs/storage.local.yaml` is ignored by Git and should hold the real
password. At startup the service reads `configs/storage.yaml`, then overrides it
with `configs/storage.local.yaml` when present.

You can still override config with environment variables or flags when needed:

```bash
export WOUNDCARE_DATABASE_URL='postgresql://woundcare:change-me@127.0.0.1:5432/woundcareai'
export WOUNDCARE_STORAGE_ROOT='/data/code/WoundCareAI'
```

Or:

```bash
python scripts/perception/segmentation/launch_prompt_annotator.py \
  --manifest data/processed/segmentation/manifest_web.csv \
  --prompts-json data/processed/segmentation/prompts_web.json \
  --database-url "$WOUNDCARE_DATABASE_URL" \
  --storage-root /data/code/WoundCareAI
```

For a file such as:

```text
/data/code/WoundCareAI/data/processed/segmentation/imported_images/08-02.jpg
```

the database stores:

```text
data/processed/segmentation/imported_images/08-02.jpg
```

## Tables

- `patients`: patient identity and future demographic metadata.
- `wounds`: wound-level grouping for one patient. Existing data without explicit
  wound IDs is mapped to `<patient_id>:default`.
- `visits`: timepoints for a patient.
- `wound_images`: one image at one visit for one wound.
- `segmentation_prompts`: prompt history.
- `masks`: SAM2/manual/refined masks and polygon URIs.
- `calibrations`: ruler calibration points and mm-per-pixel scales.
- `calibration_candidates`: auto-detected ruler candidates, detector metadata,
  review status, and error metrics after human confirmation. This table is the
  seed dataset for future ruler/keypoint model training.
- `measurements`: area/perimeter/length/width measurements linked to image,
  mask, and calibration.

## Ruler Calibration Digitalization

The quantification page stores both the machine proposal and the final reviewed
calibration:

- Auto detection creates a `calibration_candidates` row with `candidate_id`,
  `detector_name`, `detector_version`, O/X/Y candidate points, inferred
  `scale_x_mm_per_pixel`, `scale_y_mm_per_pixel`, `quality_score`, and raw
  detection metadata.
- When the user confirms or adjusts the points, the final calibration is stored
  in `calibrations` with `auto_candidate_id` pointing back to the candidate.
- The database marks the candidate as `accepted` and records `point_error_px`
  plus `scale_error_ratio`, which can later be used to train and evaluate a
  keypoint/ruler detection model.

This keeps the clinical measurement workflow usable today while accumulating a
supervised dataset for better automation.

## Follow-Up Query Example

```sql
SELECT
    wi.patient_id,
    wi.wound_id,
    v.visit_date,
    wi.id AS image_id,
    m.area_cm2,
    m.perimeter_cm,
    m.max_length_cm,
    m.max_width_cm,
    ROUND(
        (
            FIRST_VALUE(m.area_cm2) OVER (
                PARTITION BY wi.wound_id
                ORDER BY v.visit_date, m.measured_at
            ) - m.area_cm2
        )
        / NULLIF(
            FIRST_VALUE(m.area_cm2) OVER (
                PARTITION BY wi.wound_id
                ORDER BY v.visit_date, m.measured_at
            ),
            0
        ) * 100,
        2
    ) AS area_reduction_percent
FROM wound_images wi
JOIN visits v ON v.id = wi.visit_id
JOIN measurements m ON m.image_id = wi.id
WHERE wi.patient_id = 'patient-001'
ORDER BY wi.wound_id, v.visit_date, m.measured_at;
```

## Encoding Wound IDs During the Minimal Phase

Existing manifest rows do not yet have a dedicated `wound_id` column. During the
minimal migration, add `wound_id=<id>` in `notes` when known:

```csv
patient_id,visit_id,image_id,image_path,...,notes
patient-001,2026-06-01,08-02,data/..., ...,wound_id=left-leg-lateral
```

Rows without `wound_id=...` are assigned to `<patient_id>:default`. Explicit
manifest wound IDs are also namespaced by patient in the database, so
`wound_id=left-leg-lateral` for `patient-001` becomes
`patient-001:left-leg-lateral`.
