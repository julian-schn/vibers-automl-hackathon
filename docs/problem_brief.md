# Problem Brief — Retail Replenishment Contact Routing

This brief defines the business problem, prediction target, dataset characteristics, and evaluation criteria for the hackathon classification task.

## Business Context

**Kestrel Retail Group** operates an omnichannel consumer-goods supply chain across multiple regional distribution centers and buying offices. Whenever a new seasonal assortment wave or store-replenishment drop is planned, every SKU in the replenishment plan must be routed to one of **16 internal buying and replenishment contacts** (`CONTACT_01` through `CONTACT_16`).

Routing each SKU to the right contact is operationally critical:

- Established core-assortment SKUs handled through automated framework agreements incur much lower fulfillment and ordering overhead.
- New seasonal launches, flagship-collection items, regulated goods, or international drops still undergoing catalog sign-off or vendor compliance checks must be routed to specialized merchandising contacts.
- Historically, a hand-written rule engine covered only a small subset of contacts and became impossible to maintain as vendor agreements and seasonal assortment policies evolved.

Your goal is to build an automated, reusable **multi-agent ML workflow** that profiles the data, trains and tunes CPU-friendly supervised classifiers, prevents data leakage, and produces a clean, tested, locally deployable prediction pipeline.

## Prediction Target

- **Target Column:** `contact` (present in [train.csv](../data/train.csv), withheld from [test_features.csv](../data/test_features.csv)).
- **Task Type:** 16-class supervised tabular classification (`CONTACT_01` through `CONTACT_16`).
- **Expected Output:** For every `row_id` in `test_features.csv`, predict the single most likely `contact`.

## Dataset Profile and Modeling Challenges

The dataset has been artificially generated to reflect realistic enterprise retail supply-chain data. It contains **79,997 records** split into **64,053 training rows** (~80%) and **15,944 held-out test rows** (~20%) using a group-aware stratified split so that related SKU-wave records do not leak across train and test.

Key technical challenges your workflow must handle autonomously:

1. **Severe Class Imbalance:** The most frequent class (`CONTACT_09`) accounts for ~66.8% of records, while minority classes (`CONTACT_08`, `CONTACT_12`) have ~30 training records each. Optimizing plain accuracy alone will fail on minority classes.
2. **Mixed Data Types:** The 37 features include high-cardinality categorical IDs (`distributor_id`, `assortment_wave_id`), binary flags, numeric order quantities, and 8 calendar date columns.
3. **Meaningful Missing Values:** Several columns (`distributor_hub_code`, `is_cross_border_tariff`, `compliance_check_date`, `wave_lock_date`, `safety_stock_qty`) have high or moderate missingness that often carries predictive signal (for example, an absent vendor compliance check or cross-border tariff rule).
4. **Temporal Relationships:** Relative date intervals — such as lead time between `compliance_check_date` and `store_delivery_date`, or whether `store_delivery_date` falls within `[agreement_start_date, agreement_end_date]` — are strong domain signals.
5. **Near-Constant Features:** Some columns have very low variance; your automated feature-profiling step should detect and decide how to handle them cleanly.

## Evaluation Metrics

Because of strong class imbalance, jury scoring on the held-out test set prioritizes balanced multi-class performance rather than raw accuracy:

| Metric | Role | Description |
| --- | --- | --- |
| **Macro-F1** | Primary | Unweighted mean of per-class F1 scores across all 16 classes; penalizes ignoring minority contacts. |
| **Balanced Accuracy** | Secondary | Unweighted mean of per-class recall across all 16 classes. |
| **Weighted-F1** | Diagnostic | Support-weighted F1 across all 16 classes. |
| **Accuracy** | Diagnostic | Overall fraction of exact matches (for reference only; majority class alone achieves ~66.8%). |

Teams must beat both the trivial majority-class baseline and the reference `DecisionTreeClassifier` baseline provided in [baseline_model.py](../baseline/baseline_model.py) before efficiency criteria (runtime, token cost, autonomy) are rewarded.
