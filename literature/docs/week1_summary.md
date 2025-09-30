# Week 1 Summary — Literature Review
**Project:** Explainable, Privacy-Aware AI Pipelines for Sustainable Water Resource Management

## Overview
This week I reviewed core literature on water quality monitoring, explainable AI (XAI), edge computing/TinyML, and privacy-preserving techniques (federated learning and differential privacy). The literature shows strong progress in individual components (XAI, ML models, IoT sensors, TinyML), but a clear gap remains: **a single, integrated pipeline that combines sensor fusion, privacy-preserving distributed learning, stakeholder-friendly explanations, and edge-optimized deployment.** My thesis will bridge this gap by designing, implementing, and evaluating such a pipeline with a water-quality use case.

## Key takeaways (from top papers)
- **EWAIS (Processes, 2024)**: Demonstrates ensemble models + SHAP/LIME for water classification. High accuracy; lacks privacy and edge evaluation.
- **IoT WTP (Heliyon, 2024)**: Real-time sensor deployment architecture, energy numbers, and sensor details; lacks XAI and privacy-preserving modeling.
- **MDPI Water Survey (2025)**: Broad survey pointing out the absence of combined privacy + XAI + edge solutions and lack of sustainability metrics in many ML studies.

## Identified Gaps
1. **Privacy**: Most pipelines send raw sensor data to centralized servers — lacking FL/DP solutions for water sensors.  
2. **Explainability for non-technical stakeholders**: SHAP/LIME are used, but often only for technical audiences. There is need for simplified rule-based or community-friendly explanations.  
3. **Edge optimization & sustainability metrics**: Few papers measure energy per inference, memory footprint, or CO₂ impact.  
4. **Unified evaluation**: Lack of studies comparing centralized vs FL vs edge-only solutions on the same dataset with metrics across accuracy, privacy (ε), latency, and energy.

## Immediate next experiments (Week 2 plan preview)
1. **Data & baseline**: Download Water Quality / Potability dataset (Kaggle) and reproduce EWAIS baseline (stacked ensemble + SHAP).  
2. **XAI**: Generate SHAP explanations and design an alternate “rule-based” explanation layer for community use. Measure explanation generation time.  
3. **Edge simulation**: Convert the best model to TFLite/ONNX, quantize to INT8, measure latency on laptop and extrapolate to Raspberry Pi.  
4. **Privacy prototype**: Implement a simple federated learning loop (Flower) with 5 simulated clients and test local training + secure aggregation. Add basic DP noise to client updates and monitor accuracy/utility tradeoffs.

## Deliverables for Week 1 (completed / in-progress)
- `literature/` folder created with PDFs (papers 1–10). *(action: download PDFs)*  
- `references.bib` started with key BibTeX entries. *(action: copy/paste BibTeX)*  
- `literature_notes.md` (detailed notes for ~20 papers) — **created**.  
- `week1_summary.md` — **this file** (copy to `docs/`).

## Notes & decisions
- I will prioritize **EWAIS** reproduction first because it provides the most direct baseline for XAI comparisons.  
- Use Flower for federated experiments (simulation on laptop) before moving to real Raspberry Pi clients.  
- For DP, start with per-round Gaussian noise in gradient updates (Opacus or TF-Privacy). Use ε budget of ~1.0 as a target and compare utility degradation.

---

**Prepared by:** Suhaib Shafi Jan  
**Date:** 30/09/2025

