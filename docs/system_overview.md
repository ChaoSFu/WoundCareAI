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
