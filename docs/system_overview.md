# System Overview

This document provides a high-level overview of the AI-enabled wound assessment platform. It outlines the major components, data flow, and integration points for clinical workflows.

## Components
- AI Perception Module (computer vision)
- Structured Representation Layer (JSON schema)
- LLM Module (reporting and recommendations)
- Longitudinal Analysis Module (progress tracking)
- Clinical Human-in-the-loop integration

## Data Flow
1. Image capture and metadata intake
2. Perception pipeline outputs structured wound features
3. Structured schema stores standardized observations
4. LLM generates clinical reports and suggestions
5. Longitudinal module evaluates trends over time
6. Clinician reviews, validates, and finalizes outputs

## Related Design Docs
- Segmentation annotation workflow: `/Users/chao/code/codex/WoundCareAI/docs/perception/segmentation/annotation_workflow.md`
- Prompt annotation web tool: `/Users/chao/code/codex/WoundCareAI/docs/perception/segmentation/prompt_annotation_web.md`
- Wound quantification roadmap: `/Users/chao/code/codex/WoundCareAI/docs/perception/quantification/ai_enabled_wound_quantification_plan.md`
- Evidence-guided adaptive interview design: `/Users/chao/code/codex/WoundCareAI/docs/evidence_guided_adaptive_interview.md`
- A phase product spec (offline corpus governance and SOP construction): `/Users/chao/code/codex/WoundCareAI/docs/product/offline_corpus_sop_product_spec.md`
- Interview corpus and SOP bootstrap: `/Users/chao/code/codex/WoundCareAI/docs/interview_corpus_sop_bootstrap.md`
- Interview Web workflow and server setup: `/Users/chao/code/codex/WoundCareAI/docs/interview_web_workflow.md`

## Evidence-Guided Adaptive Interview

The next system layer should collect patient-reported history through a guided dialogue, fill missing structured facts, and route unresolved or protocol-defined concerns to a clinician. The interview should use a clinician-approved, versioned question flow. Language models may extract facts and phrase approved questions in plain language, while deterministic rules control question eligibility, required fields, stop conditions, and escalation. See the detailed [adaptive interview design](/Users/chao/code/codex/WoundCareAI/docs/evidence_guided_adaptive_interview.md).
