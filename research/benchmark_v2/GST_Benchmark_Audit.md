# GST Sentinel | Synthetic GST benchmark v2.1

**Dataset quality audit and research notes**

All figures in this report are calculated from generated CSVs and executed scikit-learn experiments. They are **not real GSTN observations, regulatory findings or results from a trained T-GNN**.

## Executive summary

Generated and validated 31,000 fictional companies and 400,000 invoices in 12 distinct configurations, including 23,098 synthetic fraud-labelled invoices (5.77%), 2,704 simulated shell labels, and 258,450 normal edges in deliberately constructed non-dyad motifs. All 12 passed structural checks. The former six datasets were not changed.

The benchmark is designed to test generalisation, not hit a particular accuracy. Lower scores are not automatically better. The independent held-out environments share the simulator but differ in entity population, time, sector composition, dependence structure and motif mixture.

## 1. Research evidence and simulation assumptions

| Source | Documented evidence | Design implication |
| --- | --- | --- |
| CBIC Circular 171/03/2022-GST, 6 July 2022 [1] | Fake invoices can concern an absence of underlying supply and improper input-tax-credit claims. | Simulated supply status is latent; tax arithmetic alone does not determine labels. |
| DGGI Pune, PIB, 10 Oct 2024 [2] | Investigators reported fake invoices and e-way bill records connected to fictitious entities. | Documentation-presence flags are not conclusive; both classes have them. |
| DGGI Bengaluru, PIB, 11 July 2025 [3] | Investigators reported circular trade and shell-entity involvement. | Closed cycles and multi-entity graph patterns are included alongside normal motifs. |
| Mehta et al., arXiv:2208.07660 (2022) [4] | Graph representation learning was studied on Telangana commercial-tax data. | Use directed transaction graphs and independent environments; no access to their confidential source data. |
| Mehta et al., Data Analytics 2017 [5] | Directed multigraph approaches examined circular trade using Telangana commercial-tax data. | Legitimate graph cycles are not automatically positives. |

The enforcement releases describe reported investigations, not population-level prevalence or adjudicated guilt. All simulation rates, distributions, times, business types, risks and event sizes are assumptions selected for a heterogeneous research benchmark, not estimates extracted from those cases. GST rate fractions are simplified and not a tax-law or HSN validation model. No private taxpayer information was used.

## 2. Generator design

- Independent seeds, unique fictional GSTIN-shaped keys (deliberately non-valid check characters), random neutral company names, randomized invoice IDs; company rows shuffled, invoices sorted by timestamp.

- A latent business scale and operating profile drive overlapping capital, employee count, compliance, activity and registration ages. Shell status and invoice fraud are separate simulated targets.

- Shared background event generator creates repeating counterparties, chains, cycles, stars and community interactions, with sector-dependent values, seasonality, heterogeneous activity and different transaction histories. Both positive and negative labels occur in the same motif families.

- Latent simulated supply-status probability depends on event topology and a persistent, noisy operational profile shared with observable activity. Event-level positives are synthetic ground truth, not inferred from tax arithmetic. The latent variables are not exported. The simulation does not model actual goods, bank payments, input tax credit returns or legal intent.

- Invoice values and rates are drawn from shared sector distributions. Recording noise in GST arithmetic is generated independently of the target label; total amount always reconciles to recorded taxable + GST amounts. No e-way bill flag is determinative.

- Design revision: a pilot with a weaker relationship between latent risk and observed history gave pooled invoice AP 0.0506 (history logistic) versus 0.0465 prevalence. It was treated as development evidence, not a final test. The final simulator was revised once to introduce a coherent common cause linking operational profile, activity and event timing; regenerated with a new master seed and fresh held-outs. No target metric was set; no post-final-audit data tuning was performed.

## 3. Dataset inventory and prevalence

| Dataset | Environment | Role | Companies | Invoices | Fraud | Fraud % | Shells | Hard negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dataset_01 | General mixed economy | train | 2,000 | 25,000 | 1,361 | 5.44% | 177 | 13,775 |
| dataset_02 | Manufacturing supply networks | train | 2,500 | 35,000 | 1,777 | 5.08% | 230 | 23,386 |
| dataset_03 | Wholesale and retail networks | train | 3,000 | 40,000 | 1,629 | 4.07% | 255 | 24,694 |
| dataset_04 | Services and mixed supplies | train | 1,800 | 20,000 | 839 | 4.20% | 149 | 8,990 |
| dataset_05 | Circular network benchmark | train | 2,500 | 30,000 | 2,229 | 7.43% | 215 | 19,984 |
| dataset_06 | Multi-counterparty benchmark | train | 2,200 | 25,000 | 1,774 | 7.10% | 200 | 16,896 |
| dataset_07 | Entity behaviour benchmark | train | 2,500 | 30,000 | 1,762 | 5.87% | 223 | 17,983 |
| dataset_08 | Mixed network activity | train | 3,000 | 40,000 | 2,516 | 6.29% | 262 | 28,542 |
| dataset_09 | Hard-negative network environment | validation | 2,500 | 35,000 | 1,373 | 3.92% | 229 | 25,414 |
| dataset_10 | Seasonal demand environment | validation | 3,000 | 40,000 | 1,984 | 4.96% | 241 | 25,952 |
| dataset_11 | Unseen community and recurrence mix | test | 2,500 | 30,000 | 1,596 | 5.32% | 240 | 22,134 |
| dataset_12 | Independent shifted stress environment | test | 3,500 | 50,000 | 4,258 | 8.52% | 283 | 30,700 |

Hard negatives are ordinary invoices within simulator-generated chain, cycle, star or community events; they are not all empirically difficult examples. All categories except Normal represent synthetic positive scenarios. No incident IDs are part of the original schema; motif counts in metadata are aggregate only.

## 4. Motif overlap and shortcut checks

| Motif | Normal invoices | Fraud invoices | Normal events | Fraud events |
| --- | --- | --- | --- | --- |
| dyad | 118,452 | 4,594 | 39,575 | 1,516 |
| chain | 79,389 | 5,272 | 13,281 | 888 |
| cycle | 56,515 | 4,779 | 9,451 | 809 |
| star | 63,290 | 4,453 | 10,572 | 737 |
| community | 59,256 | 4,000 | 9,866 | 693 |

Tax consistency and e-way bill rates by label (mismatch = absolute tax arithmetic residual above INR 0.05):

| Dataset | Normal mismatch | Fraud mismatch | Normal EWB | Fraud EWB | Normal median INR | Fraud median INR |
| --- | --- | --- | --- | --- | --- | --- |
| dataset_01 | 1.33% | 1.25% | 68.04% | 68.19% | 144,547 | 140,583 |
| dataset_02 | 1.64% | 1.69% | 72.46% | 71.58% | 181,030 | 173,717 |
| dataset_03 | 1.77% | 1.96% | 71.78% | 70.66% | 167,649 | 163,579 |
| dataset_04 | 1.00% | 1.55% | 53.56% | 52.68% | 138,488 | 160,080 |
| dataset_05 | 1.37% | 1.57% | 66.98% | 66.13% | 143,423 | 132,415 |
| dataset_06 | 1.52% | 1.92% | 64.33% | 61.56% | 101,924 | 94,386 |
| dataset_07 | 1.79% | 1.59% | 68.82% | 69.52% | 150,708 | 164,160 |
| dataset_08 | 1.19% | 0.91% | 67.28% | 68.40% | 145,032 | 158,616 |
| dataset_09 | 1.41% | 1.68% | 67.28% | 66.57% | 139,030 | 138,725 |
| dataset_10 | 1.49% | 1.51% | 64.70% | 64.21% | 100,612 | 101,555 |
| dataset_11 | 1.80% | 2.01% | 72.24% | 74.31% | 179,174 | 171,071 |
| dataset_12 | 1.20% | 1.06% | 71.25% | 69.61% | 160,538 | 160,460 |

Single-feature check: a depth-3 decision tree is fit on D01–08 and scored on D11–12 using one observable feature. Highest AP observable static or causal-history features shown below, plus both GST-mismatch features. AP (average precision) of an uninformative constant-score model equals positive prevalence.

| Task | Feature | AP | ROC-AUC | Prevalence |
| --- | --- | --- | --- | --- |
| invoice | seller_recency | 0.0774 | 0.5221 | 0.0732 |
| invoice | prior_pair_count | 0.0759 | 0.5181 | 0.0732 |
| invoice | buyer_type_Trading_Intermediary | 0.0759 | 0.5181 | 0.0732 |
| invoice | seller_type_Trading_Intermediary | 0.0759 | 0.5180 | 0.0732 |
| invoice | buyer_type_Construction | 0.0759 | 0.5189 | 0.0732 |
| shell | log_staff | 0.1074 | 0.5679 | 0.0872 |
| shell | log_capital | 0.1065 | 0.5766 | 0.0872 |
| shell | log_in_value | 0.0992 | 0.5530 | 0.0872 |
| shell | log_age | 0.0982 | 0.5454 | 0.0872 |
| shell | compliance | 0.0977 | 0.5351 | 0.0872 |
| invoice | gst_mismatch_ratio | 0.0733 | 0.5007 | 0.0732 |
| invoice | gst_mismatch_log | 0.0731 | 0.4997 | 0.0732 |

The one-feature test is a diagnostic and not a proof of fairness. Multiple-feature interactions could still encode simulator artefacts. IDs and labels are never treated as model features.

## 5. Holdout evaluation and baseline classifiers

**Fixed split:** D01–08 (245,000 invoices, calendar 2024 observation window) train, D09–10 (75,000 invoices, 2025) validation, D11–12 (80,000 invoices, 2026) final test. Entity and invoice identities are disjoint. All are generated data, including synthetic years. These are distinct scenarios, not independent real-world cohorts or entirely unseen motif families.

Static features: observable invoice fields, tax residuals, cyclic time encoding, same-state indicator and static company fields (registration age at dataset start, capital, staff, business type, compliance). History features add prior degrees, distinct counterparties, repeat/reverse edges, prior two-hop closure, recency and amount deviation. All edge history uses strictly earlier events and never uses actual labels. Shell baseline history uses first 65% of each dataset by time, then predicts separate shell labels at that fixed observation horizon.

Logistic regression (balanced class weights) and Random Forest (50 trees, depth 12, training sample cap 50,000 per tree) trained on training environments. StandardScaler fit only on train. Threshold maximizes F1 on validation only; final testing uses that frozen threshold. Always-normal has a constant probability and never flags any invoice. Permuted-label logistic trains on shuffled training labels and is a diagnostic, not a significance test.

| Task | Features | Classifier | Accuracy | Precision | Recall | F1 | AP | ROC-AUC | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| invoice | static | always_normal | 92.68% | 0.00% | 0.00% | 0.0000 | 0.0732 | 0.5000 | 0.0000 |
| invoice | static | logistic | 50.49% | 7.63% | 51.88% | 0.1330 | 0.0801 | 0.5171 | 0.0118 |
| invoice | static | random_forest | 29.11% | 7.34% | 74.77% | 0.1337 | 0.0734 | 0.5018 | 0.0016 |
| invoice | history | logistic | 46.11% | 7.88% | 59.57% | 0.1392 | 0.0818 | 0.5330 | 0.0242 |
| invoice | history | random_forest | 50.92% | 7.71% | 52.07% | 0.1344 | 0.0778 | 0.5217 | 0.0151 |
| invoice | history | logistic_permuted_labels | 22.28% | 7.47% | 84.46% | 0.1372 | 0.0793 | 0.5270 | 0.0126 |
| shell | static | always_normal | 91.28% | 0.00% | 0.00% | 0.0000 | 0.0872 | 0.5000 | 0.0000 |
| shell | static | logistic | 81.73% | 14.05% | 21.41% | 0.1697 | 0.1262 | 0.5986 | 0.0740 |
| shell | static | random_forest | 76.53% | 11.75% | 26.00% | 0.1619 | 0.1135 | 0.5774 | 0.0526 |
| shell | history | logistic | 68.35% | 12.16% | 42.26% | 0.1888 | 0.1255 | 0.5984 | 0.0804 |
| shell | history | random_forest | 76.22% | 13.19% | 30.98% | 0.1850 | 0.1176 | 0.5884 | 0.0805 |
| shell | history | logistic_permuted_labels | 10.10% | 8.66% | 97.51% | 0.1590 | 0.0823 | 0.4687 | -0.0155 |

Held-out per-environment detail is in baseline_metrics.csv, including confusion matrices and thresholds. The sector_subgroup_metrics.csv file reports observed seller-sector and company-sector performance of the history baselines, with group support, prevalence, AP and confusion counts; no protected attributes are available, and unequal subgroup metrics do not alone establish discrimination.

**Invoice task:** the test prevalence is 7.32%; always-normal accuracy is 92.68% with zero recall. Best audited non-control AP is 0.0818 (history logistic); history logistic AP 0.0818, shuffled-label control AP 0.0793. These baselines quantify separability, not T-GNN results.

**Shell task:** the test prevalence is 8.72%; always-normal accuracy is 91.28% with zero recall. Best audited non-control AP is 0.1262 (static logistic); history logistic AP 0.1255, shuffled-label control AP 0.0823. These baselines quantify separability, not T-GNN results.

**Audit verdict:** no dominant single-feature shortcut was detected in this test, but invoice history adds only modest AP lift and the shuffled-label control is close to the trained baseline. The current data is appropriate for a challenging synthetic stress test, not established as a sufficiently learnable main training benchmark. The shell task has modest signal. Do not interpret lower accuracy as realism.

## 6. Integrity and leakage tests

- Exact 8-/11-column schemas, expected system-wide row counts, no missing cells, unique keys across datasets, all endpoints present, no self-invoices, binary labels and consistent category labels.

- Date parsing and chronological order verified, all company registrations precede all invoices in their dataset; timestamps stay inside declared observation window. Taxable + recorded GST equals total within half a paisa. Each CSV matches its SHA-256 in manifest. Dataset 01 was independently regenerated and both CSV hashes matched byte-for-byte.

- Feature allow-list excludes label columns, raw IDs, company names, dataset IDs and metadata. Training, validation and test are separate environments. The audit checks causal history by recomputing a prefix without its future edges and comparing features exactly.

- These checks apply to the supplied baseline scripts, not retrospectively to the user’s Antigravity/T-GNN code. Verify its graph construction, memory state, loss and split independently.

## 7. Limitations and interpretation

- Synthetic supply labels are not verified Indian GST fraud; hidden operational profiles and motif assumptions may be wrong. There is no real-world representativeness or fairness guarantee. Neither the case reports nor the simulations establish population fraud prevalence.

- The coarse fields cannot establish actual movement of goods, tax credit eligibility, company ownership, collusion or legal shell-company status. Labelled categories are scenario proxies, not proof of specific crimes. Event group identifiers are intentionally absent to preserve schema: exact injected-ring recovery cannot be scored from the CSVs alone.

- Graph structure is intentionally overlapping. The benchmark can be difficult or have weak signal because the true simulated context is hidden. Baseline AP near prevalence is a warning about weak distinguishability, not automatic proof the benchmark is superior; compare T-GNN, static GNN, a no-temporal model and simple baselines before making claims. Do not artificially lower or raise accuracy.

- Accuracy may still exceed 98% in low-prevalence scenarios even when no fraud is detected. Always provide baseline, F1, AP and confusion matrix. Held-outs differ in distribution but share one simulator; an entirely new mechanism or authorized real GST data is needed for stronger external validity.

- No actual T-GNN was trained in this delivery. Antigravity must run the existing model on the fixed split; report performance honestly, including weak results. The existing six datasets remain unchanged.

## 8. Reproduction and integration

Run with Python 3.10+ and the pinned dependencies in requirements_benchmark.txt. The generator refuses to overwrite an existing target directory. Master seed: 4202801. Independent per-environment seeds are in summary.csv and metadata.json.

`python generate_gst_benchmark.py --output gst_benchmark_reproduction`

`python audit_gst_benchmark.py --data gst_benchmark_v2 --out audit_reproduction`

See ANTIGRAVITY_INTEGRATION.md for the ready-to-paste project prompt and precautions. See audit/validation.json, dataset_quality.csv, baseline_metrics.csv, single_feature_shortcuts.csv and sector_subgroup_metrics.csv for detailed evidence.

## References

[1] Central Board of Indirect Taxes and Customs (2022), Circular No. 171/03/2022-GST. https://cbic-gst.gov.in/pdf/Circular-171-03-2022-GST.pdf

[2] Press Information Bureau, Ministry of Finance (10 October 2024), DGGI Pune fake ITC investigation. https://www.pib.gov.in/PressReleasePage.aspx?PRID=2063943

[3] Press Information Bureau, Ministry of Finance (11 July 2025), DGGI Bengaluru shell companies investigation. https://www.pib.gov.in/PressReleaseIframePage.aspx?PRID=2144036

[4] P. Mehta, S. Bhargava, M. R. Kumar, K. S. Kumar, and C. S. Babu (2022), Representation Learning on Graphs to Identifying Circular Trading in Goods and Services Tax, arXiv preprint 2208.07660. https://arxiv.org/abs/2208.07660

[5] P. Mehta, J. Mathews, S. V. K. V. Rao, K. S. Kumar and C. S. Babu (2017), A Graph Theoretical Approach for Identifying Fraudulent Transactions in Circular Trading, DATA ANALYTICS 2017, pp. 28–33. https://personales.upv.es/thinkmind/DATA_ANALYTICS/DATA_ANALYTICS_2017/data_analytics_2017_2_30_60050.html
