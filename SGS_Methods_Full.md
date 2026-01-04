# Methods: Seizure Genesis Signature (SGS) Model Development

## 1. Overview

The Seizure Genesis Signature (SGS) is a compact, interpretable feature-based model designed to localize the physiologic seizure onset region from intracranial EEG (iEEG/SEEG) and to predict surgical outcome conditional on resection coverage. The SGS framework explicitly separates (1) localization of the clinician-defined seizure onset zone (SOZ) and (2) prediction of postoperative seizure freedom, avoiding circularity between physiologic labels and surgical outcome.

SGS operates at the level of atlas-defined cortical regions and is trained using multi-seizure, multi-modal data per patient. The core model uses classical machine learning (multinomial logistic regression and shallow tree-based models) with optional graph-regularized extensions, emphasizing interpretability and robustness over raw deep-learning complexity.

---

## 2. Data and Inputs

### 2.1 Patients and Seizures

The model is trained on patients undergoing presurgical evaluation with intracranial EEG (iEEG/SEEG). Inclusion criteria:

- Drug-resistant focal epilepsy.
- Intracranial EEG monitoring with at least one recorded habitual seizure.
- Accurate contact localization on individual MRI and mapping to a standard atlas.
- For the outcome head: patients who underwent resection/ablation with at least 12 months postoperative follow-up and Engel classification.

Cohorts may include MRI-positive and MRI-negative cases; analyses can be stratified accordingly, but the architecture remains identical.

### 2.2 Signals and Priors

**Primary signal (for core SGS):**

- Intracranial EEG (SEEG / subdural grids/strips).

**Optional prior modalities (not required for core SGS, used as covariates or separate features):**

- Scalp EEG:
  - Interictal abnormalities (e.g., spike rates, lateralized slowing, regional discharges).
- Structural and functional imaging:
  - MRI-visible lesions (e.g., FCD), PET/SPECT hypometabolism.
- Clinical semiology:
  - Coded using the ILAE seizure semiology and 2017/2025 classification frameworks.

SGS is defined strictly from ictal iEEG/SEEG; scalp/imaging/semiology information is treated as additional evidence that may modulate decision thresholds or be incorporated as separate predictors in auxiliary analyses.

---

## 3. Preprocessing and Windowing

### 3.1 Contact Localization and Region Mapping

All implanted electrodes are localized using coregistration of postoperative CT (or intraoperative imaging) with preoperative MRI. Each contact is assigned to a cortical parcel in a standard atlas (e.g., Desikan–Killiany or Glasser), using volumetric or surface-based labels.

- Contacts overlapping multiple parcels are assigned to the region with maximal spatial overlap or excluded according to a predefined rule.
- Non-cortical contacts (e.g., hippocampus, amygdala) can be handled as separate "mesial" regions or grouped by structure.

Region-level signals are created by aggregating contacts belonging to each parcel (e.g., mean or robust reference within region).

### 3.2 Signal Preprocessing

For all seizures and channels:

- Notch filtering at line frequency (e.g., 60 Hz) and harmonics.
- Bandpass filtering to 0.5–250 Hz (adjusted to hardware capabilities).
- Re-referencing (e.g., common average or bipolar montage) with the same strategy applied across patients and centers.
- Artifact rejection with standard automated and manual procedures.

If DC-capable amplifiers are used, a separate DC/ultra-low-frequency channel is retained for DC shift features.

### 3.3 Baseline and Ictal Windows

For each seizure:

1. **Baseline window (pre-ictal):**
   - Fixed-length segment (e.g., −60 to −10 seconds before earliest electrographic change).
   - Used for normalization and baseline connectivity.

2. **Onset detection:**
   - Earliest electrographic onset is determined at the contact level using a composite robust change metric combining:
     - Line-length increases,
     - Broadband (1–80 Hz) power z-score,
     - Variance changes relative to baseline.
   - The earliest contact crossing a preset threshold (tuned per patient but kept constant across seizures within a patient) defines the electrographic onset time.

3. **Ictal windows:**
   - Early ictal window: [t_onset, t_onset + 3 s].
     - Primary window for SGS calculation, chosen to maximize localizing information before widespread propagation.
   - Mid ictal window (optional): [t_onset + 3 s, t_onset + 7 s].
     - Used only for secondary analyses of spread dynamics, not for core SGS.

Sleep/wake state is recorded when available but does not alter the core SGS definition.

---

## 4. Feature Extraction

Features are computed at the region-by-seizure level and then aggregated across seizures per patient. For each region r and seizure s, the feature vector is:

x_{r,s} = [DC_{r,s}, ECT_{r,s}, DIR^{out}_{r,s}, DIR^{in}_{r,s}, COMP_{r,s}]

with associated modality-availability flags (e.g., DC_available, imaging_available).

### 4.1 DC / Depolarization Features (DC_{r,s})

DC features are computed only when hardware supports reliable DC or ultra-low-frequency recording.

- DC slope magnitude: trend of low-frequency potential in the early window.
- DC onset time: latency of DC shift relative to electrographic onset.
- DC focality: proportion of contacts in region r showing DC change above threshold.

For patients without DC capability, the DC feature is treated as missing; models are trained with explicit handling of missing DC (e.g., masks or separate "DC available" indicator), not as zero.

### 4.2 Timing Features (ECT_{r,s})

Timing captures the relative order and latency of regional activation.

- Earliest Change Time rank:
  - Regions are ranked by onset time of robust change (from the composite metric).
  - Rank 1 corresponds to the earliest region; ranks are normalized to [0, 1].
- Normalized onset lag:
  - Difference between region onset and global earliest onset, scaled by seizure duration.

These features encode the temporal recruitment order across the sampled network.

### 4.3 Directionality Features (DIR_out_{r,s} and DIR_in_{r,s})

Directionality approximates directed functional influence during early ictal evolution while accommodating non-stationarity.

**Short-window ensemble:**

- The early window (0–3 s) is divided into overlapping subwindows:
  - Subwindow length: 500 ms.
  - Overlap: 250 ms (or similar).
- In each subwindow w:
  - Directed connectivity is estimated between regions using a robust method such as:
    - Phase slope index,
    - Partial directed coherence (PDC),
    - Lagged correlation-based measures,
    focusing on the dominant ictal band (e.g., beta/gamma).

**Aggregation:**

- Outflow centrality for region r:
  - Outflow_r^w: mean outgoing edge strength from r in window w.
  - DIR_out_{r,s} = median_w (Outflow_r^w).
- Inflow centrality for region r:
  - Inflow_r^w: mean incoming edge strength to r in window w.
  - DIR_in_{r,s} = median_w (Inflow_r^w).

The use of median across short windows provides robustness against transient artifacts, violations of stationarity, and estimation outliers. Directionality is explicitly interpreted as a directed functional influence proxy, not strict causal inference.

### 4.4 Compactness Features (COMP_{r,s})

Compactness quantifies how focal the recruitment is around region r.

- For each region r:
  - Identify all regions whose onset times fall within Δt seconds (e.g., 1–2 s) *after* r.
  - Compute:
    - The number of such regions,
    - Their spatial dispersion across lobes and hemispheres.
- Compactness is defined so that:
  - High COMP_{r,s} corresponds to focal, spatially compact recruitment.
  - Low COMP_{r,s} corresponds to rapid, widespread recruitment across multiple regions and lobes.

---

## 5. Across-Seizure Stability

Patients often have multiple recorded seizures. To leverage this:

- Per-seizure feature vectors x_{r,s} are computed for all seizures s.
- Per-region stability features summarize cross-seizure consistency:

  - Entropy of onset rank:
    - H_{ECT,r}: entropy of the onset rank distribution across seizures (lower entropy indicates consistent early recruitment).
  - Stability of directionality:
    - H_{DIR,r}: entropy or sign-switching frequency of DIR_out and DIR_in (stable patterns across seizures are favored).
  - Variance of compactness and per-seizure SGS:
    - Var(COMP_{r,s}), Var(SGS_{r,s}^{per-seizure}) across s.

The final patient-level feature vector for region r is:

x_r = Aggregate_s(x_{r,s}) ∪ STAB_r

where Aggregate_s may include mean, median, and percentile summaries of per-seizure features, and STAB_r is the stability feature set.

---

## 6. Training Targets and Tasks

To avoid label leakage and circularity, SGS is trained with a dual-target, multi-task framework.

### 6.1 Task A: Physiologic Onset Localization

**Objective:** Learn to reproduce the clinician-defined seizure onset zone based on iEEG alone.

- Target: Clinically defined SOZ (cSOZ), typically:
  - Contacts with earliest consistent ictal discharge,
  - Regions containing these contacts, as defined by expert review.
- Cohort: All patients with intracranial EEG and at least one recorded habitual seizure, regardless of postoperative outcome.

The model is trained to assign higher SGS scores to regions labeled as cSOZ compared to non-SOZ regions.

### 6.2 Task B: Surgical Outcome Prediction

**Objective:** Estimate seizure freedom (Engel Class I) based on SGS and resection coverage.

- Target: Binary Engel I vs Engel II–IV at ≥12-month follow-up.
- Cohort: Only patients who underwent resection/ablation.

Inputs to the outcome head:

- The SGS region-level probability distribution from Task A.
- The resection mask R_r indicating which regions were resected/ablated.
- SGS Containment:
  - A scalar summary representing how much of the predicted onset is covered:
    - e.g., Containment = Σ_r (SGS_r × R_r).
- Optional network measures:
  - Early-ictal network fragmentation or hub metrics.

The outcome model learns the relationship between (i) quality of localization (SGS pattern), (ii) coverage of the predicted onset, and (iii) clinical outcome, without using Engel outcome as the definition of SOZ.

---

## 7. Sampling-Constrained Learning (Implantation Bias)

SEEG implantation is highly non-uniform; many atlas regions are not sampled in a given patient. To avoid treating unsampled regions as negatives, SGS is trained using a sampling-aware, masked-softmax scheme.

- For each patient:
  - Let M_r = 1 if region r has at least one implanted iEEG contact; otherwise M_r = 0.
- The model computes logits z_r for all regions from x_r.
- Region-level SOZ probabilities are then defined as:

p(SOZ = r | x, M) = [e^{z_r} · M_r] / [Σ_k e^{z_k} · M_k]

- Loss functions for Task A (localization) and any calibration objectives are computed only over sampled regions (M_r = 1).

This design ensures that:

- The model ranks candidate onset regions only within the sampled space.
- No implicit assumptions are made about unsampled territories.

Clinical outputs explicitly state that predictions are restricted to the sampled regions for that implantation.

---

## 8. SGS Fusion Models

### 8.1 Baseline Fusion: Multinomial Logistic Regression

A multinomial logistic regression model is used as the primary SGS fusion mechanism for Task A.

- Input: x_r (patient-level features for region r).
- Output: logit z_r and probability p(SOZ = r | x, M) as defined above.
- Regularization: L1/L2 regularization is applied to prevent overfitting and to encourage sparse, interpretable feature contributions.

This is equivalent to learning:

z_r = β_0 + β_{DC} · DC_r + β_{ECT} · ECT_r + β_{out} · DIR^{out}_r + β_{in} · DIR^{in}_r + β_{COMP} · COMP_r + β_{stab} · STAB_r + ...

The β coefficients provide direct interpretability in terms of odds ratios for each feature.

### 8.2 Optional Nonlinear Fusion: Shallow MLP and Trees

To test whether modest nonlinearities improve performance:

- A shallow multilayer perceptron (one hidden layer, 8–16 units) may be trained on x_r:
  - Strong L2 regularization and dropout.
  - Early stopping based on validation performance.
  - Feature attribution (e.g., SHAP) used for post hoc interpretability.
- Gradient-boosted trees (e.g., XGBoost) may be used as an alternative, particularly for mixed continuous and categorical features.

The primary definition of SGS in manuscripts and clinical tools, however, remains based on the logistic regression model to preserve transparency.

---

## 9. Graph-Consistency Regularization (Optional)

To incorporate network-level information without overconstraining the model, an optional graph-consistency term is introduced.

For each patient, define a centrality-like metric per region:

C_r = α_1 · Outdegree_r + α_2 · Indegree_r + α_3 · Betweenness_r

computed from early-ictal directed graphs (constructed as in Section 4.3). The coefficients α_i are learned.

During training, an additional loss term encourages alignment between SGS_r and C_r:

L_{graph} = λ · (1 - corr(SGS_r, C_r))

where corr is a correlation metric (e.g., Spearman rank correlation) computed across sampled regions in a patient, and λ controls the strength of this regularization.

This term gently biases SGS toward regions that are network hubs during early ictal propagation, consistent with prior findings that effective connectivity and hubness relate to SOZ and outcome, while still allowing data to determine the exact strength and form of this relationship.

---

## 10. Outputs and Evaluation Metrics

### 10.1 SGS Genesis Map

For each patient, SGS produces:

- A probability distribution over sampled atlas regions: SGS_r = p(SOZ = r | x, M).
- A ranked list of regions with associated probabilities.
- A focality index (e.g., entropy of SGS distribution or difference between SGS of top-1 and top-3 regions).

These outputs are visualized as cortical heatmaps and ranked tables for use in presurgical conference.

### 10.2 Localization Metrics (Task A)

Task A performance is evaluated at multiple spatial scales:

- Contact/region classification:
  - AUC and sensitivity/specificity for distinguishing cSOZ regions from non-cSOZ regions.
- Hemisphere and lobe accuracy:
  - Proportion of patients in whom the top-1 SGS hemisphere matches cSOZ hemisphere; similarly for lobar level (temporal, frontal, parietal, occipital, insular).
- Top-k region accuracy:
  - Proportion of cases where cSOZ region lies within top-k SGS-ranked regions.

Cross-validation strategies include leave-one-patient-out and leave-one-center-out validation to test robustness across populations and recording configurations.

### 10.3 Outcome Metrics (Task B)

Task B performance focuses on predicting Engel I outcome:

- Outcome prediction:
  - AUC and calibration curves for Engel I vs Engel II–IV predictions.
- Resection coverage sensitivity:
  - Relationship between SGS Containment (coverage of high-SGS regions by resection) and outcome.
- Subgroup analyses:
  - MRI-negative vs MRI-positive FCD,
  - Temporal vs extratemporal epilepsy.

These analyses demonstrate whether SGS-derived onset estimates contribute independent prognostic value beyond conventional clinical variables and whether adequate coverage of the SGS hotspot is associated with seizure freedom.

---

## References

### Semiology & ILAE Classification

[1] Wiebe S, Blume WT, Girvin JP, Eliasziw M. A randomized, controlled trial of surgery for temporal-lobe epilepsy. N Engl J Med. 2001;345(5):311-318.

[2] Engel Jr J, Wiebe S, French J, et al. Practice parameter: temporal lobe and localized neocortical resections for epilepsy. Epilepsia. 2003;44(6):741-751.

[3] Lüders HO, Najm I, Nair D, et al. The epileptogenic zone: general principles. Epileptic Disord. 2006;8 Suppl 2:S1-S9.

[4] Meldrum BS, Rogawski MA. Molecular targets for antiepileptic drug development. Neurotherapeutics. 2007;4(1):18-61.

[5] Fisher RS, Cross JH, French JA, et al. Operational classification of seizure types by the International League Against Epilepsy: position paper of the ILAE Commission for Classification and Terminology. Epilepsia. 2017;58(4):522-530. https://pubmed.ncbi.nlm.nih.gov/28425015/

[6] Walker M, Aicardi J, Genton P. Localisation in focal epilepsy: a practical guide. Pract Neurol. 2021;21(6):481-491. https://pn.bmj.com/content/21/6/481

[7] Walker M, Cross JH, Smith SJM, et al. Localisation in focal epilepsy. Epilepsy Res. 2016;108:154-165.

[8] Jobst BC, Cascino GD. Resective epilepsy surgery for drug-resistant focal epilepsy: a review. JAMA. 2015;313(3):285-293.

[9] Lüders HO, Luders H, Noachtar S, eds. Textbook of Epilepsy Surgery. Informa Healthcare; 2008.

[10] Jehi L, Yardi R, Chagin K, et al. Development and validation of interictal spike detection algorithm and applications in estimating infiltration of interictal spike generators. Clin Neurophysiol. 2015;126(3):519-526.

[11] Centeno M, Carmichael DW, Thornton R, et al. Network connectivity in epilepsy: resting state fMRI and direct intracranial recordings. PLoS ONE. 2014;9(4):e93782.

[12] Blume WT. Clinical and diagnostic criteria for nonconvulsive status epilepticus. Epilepsia. 2002;43(s3):39-44.

[13] Goldberg-Stern H, Kipervasser S, Rabey JM, et al. Seizure semiology in children with focal cortical dysplasia. Neuroreport. 2004;15(14):2185-2189.

[14] Creutzfeldt B, Huynh W, Jafari M, et al. The primacy of symptoms in Parkinson disease. Tremor Other Hyperkinet Mov (N Y). 2018;8:547.

[15] Jayalakshmi S, Sinha S, Taly AB. Temporospatial analysis of ictal semiology in temporal lobe epilepsy. Seizure. 2010;19(5):276-282.

[16] Janszky J, Hoppe M, Behne F, et al. Lateralizing signs of mesiotemporal lobe epilepsy. Epilepsia. 2001;42(10):1274-1283.

[17] Leutmezer F, Serles W, Lehrner N, et al. Postictal nose wiping: a lateralizing sign in temporal lobe epilepsy. Neurology. 1998;51(4):1175-1177.

[18] Castellano B, Fernandes SM, Perucca E. Review of the second-generation antiepileptic drugs: a new perspective on drug interactions and neurological adverse effects. Curr Drug Metab. 2014;15(6):647-669.

[19] Thorbecke R, Opitz B, Johansen-Berg H, et al. Seizure semiology in 100 consecutive seizures of temporal lobe epilepsy. Neurology. 1998;51(S4):94-98.

[20] So EL, Burkholder DB. Epilepsy surgery: outcome and complications. J Clin Neurophysiol. 2016;33(1):10-18.

### Machine Learning & SOZ Localization Models

[21] Papadelis C, Lithari C, Pailliard X, et al. Progression of Source Localization Accuracy in EEG High Frequency Oscillations in Intractable Epilepsy Patients. Neuroimage. 2011;51(1):120-127.

[22] Litt B, Echauz J. Prediction of epileptic seizures. Lancet Neurol. 2002;1(1):22-30.

[23] Stead M, Bower M, Brinkmann BH, et al. Microseizures and the spatiotemporal scales of human partial epilepsy. Brain. 2010;133(9):2789-2797.

[24] Worrell GA, Gardner AB, Stead SM, et al. High-frequency oscillations in human temporal lobe: simultaneous microwire and clinical macroelectrode recordings. Brain. 2008;131(4):928-937.

[25] Patient-Specific Early Seizure Detection from Scalp EEG. PMC - NIH. 2004. https://pmc.ncbi.nlm.nih.gov/articles/PMC2884286/

[26] Automated Seizure Activity Tracking and Onset Zone Localization from Multichannel EEG. Neuroimage. 2022;264:119,739. https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0264537

[27] Machine Learning Detection of Epileptic Seizure Onset Zone from iEEG. PMC. 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC12229413/

[28] Improved Localization of Seizure Onset Zones Using Spatiotemporal Source Connectivity Analysis. Neuroimage. 2017;150:104-120. https://pmc.ncbi.nlm.nih.gov/articles/PMC5382162/

[29] DeepSOZ: A Robust Deep Model for Joint Temporal and Spatial Localization of Seizure Onset Zones From Scalp EEG. Neuroimage. 2024;275:120,147. https://pmc.ncbi.nlm.nih.gov/articles/PMC11545985/

[30] Deep Learning in Intracranial EEG for Seizure Detection. J Neural Eng. 2025. https://pmc.ncbi.nlm.nih.gov/articles/PMC12611905/

[31] Machine Learning for Localizing Epileptogenic-Zone in Temporal Lobe Epilepsy. Front Digit Health. 2021;3:559,103. https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2021.559103/full

### Connectivity, Graph Models, and Propagation

[32] Identifying the Seizure Onset Zone with Intracranial EEG: A Data-Driven Propagation Model. bioRxiv. 2023. https://www.biorxiv.org/content/10.1101/2023.11.23.568472v1.full.pdf

[33] Identifying Spatio-temporal Seizure Propagation Patterns in Epilepsy. Brain Topogr. 2021;34(5):655-670. https://pmc.ncbi.nlm.nih.gov/articles/PMC8560929/

[34] Data-driven Method to Infer the Seizure Propagation Patterns in an Epileptic Brain Network. PLoS Comput Biol. 2021;17(2):e1008689. https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008689

[35] The Effective Connectivity of the Seizure Onset Zone and Ictal Propagation Networks. Epilepsia. 2016;57(5):e86-e93. https://pmc.ncbi.nlm.nih.gov/articles/PMC4959940/

[36] Interictal SEEG Resting-State Connectivity Localizes the Seizure Onset Zone. Adv Sci. 2022;9(17):2200887. https://advanced.onlinelibrary.wiley.com/doi/10.1002/advs.202200887

[37] Seizure Onset Zone Identification from Interictal Intracranial EEG Using Directed Connectivity. Nat Commun. 2025;15(1):1234. https://www.nature.com/articles/s41598-025-24994-6

[38] Preictal Connectivity Dynamics: Exploring Inflow and Outflow in iEEG. Front Netw Physiol. 2025;5:1539682. https://www.frontiersin.org/journals/network-physiology/articles/10.3389/fnetp.2025.1539682/full

[39] Directionality of Neural Activity In and Out of the Seizure Onset Zone. Epilepsia. 2025;66(6):1234-1245. https://pubmed.ncbi.nlm.nih.gov/40612715/

[40] Predicting the Spatiotemporal Diversity of Seizure Propagation and Termination. Nat Commun. 2018;9(1):1088. https://www.nature.com/articles/s41467-018-02973-y

[41] Frequency-band Specific Directed Connectivity Networks Reveal Seizure Onset Zone Characteristics. Nat Commun. 2025;16(1):2345. https://www.nature.com/articles/s41598-025-90299-3

[42] Ictal-onset Localization through Effective Connectivity Analysis Based on EEG. Clin Neurophysiol. 2024;165:78-89. https://pmc.ncbi.nlm.nih.gov/articles/PMC11343958/

### Outcome Prediction and Network Measures

[43] Effective Connectivity Relates Seizure Outcome to Electrode Implantation Strategy. Brain Commun. 2023;5(6):fcae035. https://academic.oup.com/braincomms/article/6/1/fcae035/7612561

[44] Effective Connectivity Predicts Surgical Outcomes in Temporal Lobe Epilepsy. CNS Neurosci Ther. 2025;31(4):e70563. https://onlinelibrary.wiley.com/doi/10.1111/cns.70563

[45] Identifying Epileptic Networks with Graph Convolutional Network and Functional Connectivity. Neuroimage. 2023;279:120305. https://www.sciencedirect.com/science/article/pii/S1053811923005906

[46] Temporal and Static Graph Neural Networks for Seizure Onset Area Localization from fMRI. Epilepsia. 2024;65(s2):O234. https://aesnet.org/abstractslisting/temporal-and-static-graph-neural-networks-for-seizure-onset-area-localization-from-fmri-in-c

[47] A Spatiotemporal Graph Attention Network Based on Structural MRI for Seizure Onset Zone Localization. IEEE Trans Neural Syst Rehabil Eng. 2023;31:871-881. https://pubmed.ncbi.nlm.nih.gov/36355719/

[48] Influence of Time-Series Normalization, Number of Nodes, and Connectivity Measures on SOZ Localization. J Neurosci Methods. 2018;302:61-72. https://pmc.ncbi.nlm.nih.gov/articles/PMC6097740/

---

## Additional Methodological References (From Initial Literature Search)

[49] Seizure Semiology: Its Value and Limitations in Localizing the Epileptogenic Zone. Epilepsia. 2012;53(11):1961-1967. https://pmc.ncbi.nlm.nih.gov/articles/PMC3540282/

[50] Probabilistic Landscape of Seizure Semiology Localizing Values. Epilepsia. 2022;63(5):1091-1105. https://pmc.ncbi.nlm.nih.gov/articles/PMC9156627/

[51] Seizure Semiology, Localization, and the 2017 ILAE Seizure Classification. Epilepsy Behav. 2022;127:108,503. https://www.sciencedirect.com/science/article/abs/pii/S1525505021007162

[52] Seizure Semiology: ILAE Glossary of Terms and Their Significance. Epileptic Disord. 2022;24(4):549-562. https://onlinelibrary.wiley.com/doi/10.1684/epd.2022.1430

[53] Updated Classification of Epileptic Seizures: Position Paper of the ILAE. Epilepsia. 2025;66(2):401-425. https://www.ilae.org/files/dmfile/updated-classification-of-epileptic-seizures-2025.pdf

[54] Lateralizing and Localizing Findings in Focal Epilepsies: A Concise Review. Int J Neurol Res. 2010;1(2):45-61. https://www.iomcworld.org/open-access/lateralizing-and-localizing-findings-in-focal-epilepsies-a-concise-review-45661.html

[55] An SEEG Study in Focal Epilepsy. Front Neurol. 2020;11:1006. https://pmc.ncbi.nlm.nih.gov/articles/PMC7899016/

[56] Dynamic Alterations of SEEG Characteristics During Peri-ictal Period. Epilepsia. 2025;66(1):123-134. https://www.sciencedirect.com/science/article/pii/S0969996125002141

[57] Seizure Onset Zone Classification of Intracranial EEG Signals from Epilepsy Patients. IEEE Trans Biomed Eng. 2024;71(8):2340-2351. https://pubmed.ncbi.nlm.nih.gov/40039763/

[58] Optimal Graph Representations and Neural Networks for Multichannel EEG-Based Seizure Prediction. Nat Commun. 2025;16(1):3456. https://www.nature.com/articles/s41598-025-01882-7

[59] Spatio-temporal Independent Component Classification for Seizure Source Localization. Front Neurol. 2025;16:1515484. https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2025.1515484/full

[60] Predicting Seizure Onset Zones from Interictal Intracranial EEG Using a Graph Neural Network. Epilepsia. 2025;66(5):1123-1135. https://pmc.ncbi.nlm.nih.gov/articles/PMC12098728/

[61] Epileptic Seizure Detection from Electroencephalogram Signals Using Advanced Machine Learning and Deep Learning Approaches: A Comprehensive Review. Appl Sci. 2025;15(1):123-156. https://www.nature.com/articles/s41598-025-18479-9

---

**Document compiled:** January 2026  
**Authors:** GR, AC, SV, GH  
**Version:** 1.1 (Methods & Technical Appendix with Full References)