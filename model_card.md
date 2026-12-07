# Model Card — University Living Intent Engine MVP

## Purpose
Estimate whether a synthetic student snapshot is associated with a synthetic accommodation booking within the following 14 days. Intended use in this prototype: demonstrate a student-prioritisation workflow for human advisors.

## Model
- Algorithm: HistGradientBoostingClassifier inside a preprocessing pipeline.
- Probability calibration: sigmoid calibration with 3-fold cross-validation inside the training partition.
- Model version: `1.0.0-synthetic`.
- Synthetic dataset: 30,000 unique student snapshots.
- Inputs: 24 structured features across student stage, destination, budget, discovery, communications, booking questions and recency.
- Explicit consent is not a model feature. The UI checks consent separately before presenting a contact recommendation.

## Evaluation design
- Ordered by snapshot date.
- 70% earliest rows for training.
- 15% next rows for validation and threshold selection.
- 15% latest rows reserved for final test.
- Test size: 4,500 rows.

## Synthetic holdout metrics

| Metric | Result |
|---|---:|
| ROC-AUC | 0.821 |
| Average precision | 0.614 |
| Brier score | 0.130 |
| Brier skill vs prevalence baseline | 0.262 |
| Recall-focused threshold | 0.14 |
| Precision at recall-focused threshold | 0.360 |
| Recall at recall-focused threshold | 0.886 |
| F1 at recall-focused threshold | 0.511 |
| Balanced threshold (validation F1) | 0.31 |
| Precision at balanced threshold | 0.504 |
| Recall at balanced threshold | 0.681 |
| F1 at balanced threshold | 0.579 |

## Interpretation
The recall-focused threshold intentionally flags a broad pool to reduce missed positive synthetic outcomes. It also produces many false positives. The balanced threshold is more selective. In a real sales workflow, thresholds should be selected with advisor capacity, the cost of missed opportunities, contact fatigue and historical conversion economics in mind.

## Critical limitations
- All records and target outcomes are synthetic.
- The target is generated from a hand-designed probabilistic behavioural formula, so metrics show recovery of that formula—not observed University Living booking outcomes.
- No causal inference is performed.
- Observed signal rules in the student-scoring page are transparent evidence summaries, not local model explanations (e.g. SHAP values).
- Model scores should not trigger automated contact, eligibility decisions or student treatment without human review and consent controls.

## Required before any production pilot
1. Obtain authorised historical event data and actual booking outcomes.
2. Define a scoring timestamp and outcome window with business owners.
3. Enforce temporal feature cut-offs to prevent leakage.
4. Validate identity resolution across website/app, WhatsApp, calls and CRM.
5. Evaluate on a future time period, including calibration, precision-recall, subgroup stability and operational workload.
6. Document lawful basis, consent, opt-out, data retention and access controls.
7. Run a shadow-mode pilot with human review before any advisor prioritisation workflow.
