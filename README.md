# BPCE: within-subject brain-pharmacokinetic coupling

Reference implementation for the brain-pharmacokinetic coupling estimator (BPCE)
used in the NeuroImage Technical Notes manuscript. Given sliding-window
functional connectivity (FC) and the aligned propofol effect-site concentration
(ESC) of one subject, BPCE fits a five-fold out-of-fold Ridge model and returns
the correlation between predicted and observed ESC as a single scalar.

Public repository: https://github.com/2067020221/BPCE

A second script computes PLS, regularized CCA, kernel Ridge, and naive in-sample
correlation on the same folds; a third script compares random KFold with purged
and blocked-gap folds to quantify how much absolute coupling comes from shared
slow trends.

## Parameters

All key settings are in `config.json`: 60 TR window, 20 TR step, 60 principal
components, ridge penalty 100, five folds, fold seed 0, and shift set
{0, 20, 40, 60, 120} windows. Scripts use the same defaults as the manuscript.

## Data (not redistributed here)

- Discovery cohort: OpenNeuro `ds006623` (26 subjects, 20 with recovery-of-
  consciousness times), BOLD time series and per-TR ESC.
- External cohort: Jang et al., *Nature Communications* 15:9164 (2024),
  Dataset-2 (450-ROI GSR matrix, Figshare record 26367193, CC BY 4.0) and the
  supplementary ESC table (`41467_2024_53299_MOESM4_ESM.xlsb`).

Place the downloaded files under `data/` to match `config.json`:

    data/data_anes/LOR_ROR_Timing.csv
    data/data_anes/ts/GSR_bp/sub-*_task-imagery_run-{2,3}.tsv
    data/data_anes/esc/sub-*_task{2,3}_ESC.1D
    data/data_ext_jang2024/Dataset-2__GSR_verified.mat
    data/data_ext_jang2024/41467_2024_53299_MOESM4_ESM.xlsb
    data/data_ext_jang2024/Dataset2_ESC_beh.npz   # derived cache for external_validation.py

`Dataset2_ESC_beh.npz` holds the subject-aligned ESC table (`subjects`, `esc`, `t`)
extracted from `41467_2024_53299_MOESM4_ESM.xlsb`; it is not redistributed with
the code. `src/simulate.py`, `src/strong_baselines.py`, `src/discovery.py`, and
`src/leakage_audit.py` run from the two public datasets above alone.

## Setup

    python -m pip install -r requirements.txt

## Run

From the repository root (`src/` is added to `sys.path` by each script):

    python src/debias_2x2.py
    python src/simulate.py
    python src/strong_baselines.py
    python src/discovery.py
    python src/leakage_audit.py
    python src/external_validation.py
    python src/primary_window_audit.py
    python src/external_blocked_audit.py
    python src/incremental_controls.py
    python src/strict_causal_pk.py
    python src/oof_error_metrics.py
    python src/strict_strong_baselines.py
    python src/clinical_exploratory_primary.py
    python src/clinical_strong_baselines.py
    python src/clinical_value.py
    python src/clinical_partial.py
    python src/clinical_sensitivity_suite.py
    python src/empirical_bayes_shrinkage.py
    python src/joint_modeling.py
    python src/loo_pca_and_pk_diag.py
    python src/export_scores.py

Place the Jang et al. `.xlsb` file under `data/data_ext_jang2024/` and run
`python src/make_external_cache.py` once before `external_validation.py` to
rebuild `Dataset2_ESC_beh.npz` from the source table. Run `clinical_value.py` before `clinical_partial.py` (which annotates its JSON),
`clinical_sensitivity_suite.py` before `incremental_controls.py` (which reads
its 45-configuration grid for BH-FDR when present), `incremental_controls.py`
before `oof_error_metrics.py` and `clinical_exploratory_primary.py` (which use
its primary-protocol per-subject scores), and `strong_baselines.py` before
`clinical_strong_baselines.py` (which uses its stored per-subject OOF scores),
`incremental_controls.py`, `oof_error_metrics.py` and
`strict_strong_baselines.py` before `loo_pca_and_pk_diag.py`, and all of those
before `export_scores.py` (which writes `supplementary/per_subject_scores.csv`).

`src/config.py` (configuration loader) and `src/bpce_toolbox.py` (shared
estimator and CV utilities) are imported library modules rather than standalone
entry points. Outputs are JSON files written to `results/`, the subject-level
score table in `supplementary/`, and a comparison table in `docs/`;
`results/`, `figs/` and `docs/` are created automatically on first run.

## Interpretation note

BPCE is defined as an estimand indexed by both the fold protocol and a fixed
shared PCA basis, $\mathrm{BPCE}_{\mathcal{P},\Phi}$: zero-overlap blocked folds
with a 60-TR purge gap are the primary estimation protocol, while random KFold
is retained only as an upward-biased leakage contrast. The shared-basis
representation degrees of freedom are not included in $D_{\mathrm{eff}}$, and
participant-level inference is conditional on that shared basis; the
leave-one-subject-out audit evaluates a family of subject-specific bases
$\{\Phi_{-s}\}$ as a sensitivity analysis rather than redefining the primary
target. Out-of-fold fitting removes the $\sqrt{D/T}$ dimension inflation but
not shared-subspace representation bias or temporal autocorrelation. In the
discovery cohort the circular-shift drop is small (+0.0113, n = 20), so BPCE is
not interpreted as point-by-point phase locking. Use `leakage_audit.py`
(prospective task2 windows) and `primary_window_audit.py` (primary task2+3
windows) before comparing absolute BPCE values across protocols;
`external_blocked_audit.py` runs the same four-protocol check on Dataset-2. In
the primary window set, blocked-plus-gap folds reduce mean BPCE from 0.849 to
0.182 while the pre-specified primary ROR test is significant at its own level
(r = -0.529, p = 0.0164; permutation p = 0.0178; BH q = 0.0211 in the 9-test
exploratory association family, Holm p = 0.0665). The confirmatory test is not
declared failed solely because of the conservative exploratory Holm adjustment;
the substantive conclusion rests on the time/PK incremental controls and the
representation audit. Stronger ROR associations in the same family under
FC+strict PK (p = 0.0013) and lag-only PK history (p = 0.0022) trace to PK
history or the time index. They separate regression class from concurrent FC.

Under the primary protocol, FC-only BPCE has negative mean out-of-fold
$R^2 = -0.100 \pm 0.331$ together with positive mean Pearson $r = +0.182$.
By the residual-centering identity $r^2 = R^2 + \rho^2(1-R^2)$ with
$\rho=\mathrm{Corr}(\hat e, e-\hat e)$, negative $R^2$ with positive Pearson
requires $\rho \ne o_p(1)$: fixed-$\lambda$ ridge shrinkage and scale mismatch
between the 60-PC FC space and native ESC amplitude attenuate predicted
excursions while preserving curve ordering. Applying that identity to the 20
rows of `supplementary/per_subject_scores.csv` gives implied mean |rho| = 0.352
(median 0.350, range 0.062--0.716; all 20 rho^2 >= 0), quantifying the
residual-prediction coupling. BPCE should therefore be read as a
protocol-conditional rank/co-variation statistic, not as a stable calibrated
individual coupling index or an accurate reconstruction of absolute ESC levels.

`incremental_controls.py` and `strict_causal_pk.py` show that a linear time
index alone reproduces the ROR association (r = -0.555, vs FC-only -0.529).
PK history must be strictly causal: an earlier window-index-lagged definition
overlapped the current target window by 40 TR at lag 1 and 20 TR at lag 2,
inflating PK-only ESC prediction to 0.986 and producing an artifactual
"FC+PK abolishes ROR" result (r = -0.032); that definition is deprecated
and retained only as a documented leakage contrast. With non-overlapping
history blocks ending before the target window begins (4x60 TR; robustness
8x30 TR), PK-only gives 0.926, FC adds no ESC gain over PK history
(delta r = -0.024; 30-TR blocks -0.006), and FC+PK retains a significant
ROR association (r = -0.669; 30-TR blocks -0.595). Time-index and causal PK
history account for the ROR association in this cohort. BPCE is presented as a
measurement protocol, with that boundary made explicit.
`incremental_controls.py` also estimates `D_eff`, `T_eff`, and a
training-fold-only PCA sensitivity check. BH-FDR over the 45-configuration
sensitivity grid is computed only when the optional supplementary
`results/_bpce_clinical_suite.json` is present.

`oof_error_metrics.py` audits incremental predictions with OOF MSE, RMSE and
$R^2$ on identical folds: signed correlation differences are not performance
metrics because the linear-time baseline is negatively correlated (-0.836).
MSE is computed within each subject over that subject's 222 OOF windows in
native ESC units and only then summarized across the 20 subjects; paired
differences and their 95% bootstrap CIs (3,000 subject-level resamples) are
formed on those subject-level values, with two-sided paired t tests (df = 19).
FC reduces MSE over linear time (delta MSE = -0.321, 95% CI [-0.404, -0.239],
p = 5.0e-7, 18/20 improved) and over spline time (-0.718, [-0.848, -0.580],
20/20 improved), but not over strictly causal PK history (+0.038,
[+0.024, +0.053], 1/20 improved). `clinical_exploratory_primary.py` and
`clinical_strong_baselines.py` report exploratory clinical-endpoint metrics
(AUC, Cox, decision curve) under primary and random-fold protocols: primary
BPCE gives AUC 0.727 (Cox HR 2.03) for later emergence, lower than linear time
(AUC 0.859), and comparable to the six OOF strong baselines (AUC 0.747-0.808).
These exploratory endpoints define the boundary of interpretation rather than
a clinical claim. Among the strong baselines only KRR_OOF is nonlinear.
BPCE's distinction is tuning-free lightweight fixed configuration, analytically
transparent linear coefficients in the shared PC subspace, and the
protocol-dependent estimand with three bias layers.

`strict_strong_baselines.py` recomputes the key strong baselines under the
primary blocked-plus-60-TR-gap protocol on identical folds, with all tuned
baselines selecting hyperparameters by blocked inner CV with a 3-window purge
gap inside each outer training fold (lag baselines use a purge of at least
lag+1 windows). Fixed-alpha BPCE gives the lowest OOF MSE among the five
FC-to-ESC estimators (tuned comparators minus BPCE: delta MSE +0.047 to
+0.082, paired p <= 0.019), while KRR_OOF loses its legacy random-fold
numerical edge (+0.074, p = 0.0026) and Lag1/Lag3 are numerically slightly
lower (delta MSE -0.003 and -0.008, both 95% CIs including zero) with stronger
ROR associations. Main-text Table 1 is the result scope map, Table 2 the
zero-coupling $2\times2$ attribution, Table 3 the primary-protocol
coupling/representation audit, Table 4 the primary-protocol incremental OOF
error audit, and Table 5 the primary-protocol strong baselines; legacy
random-fold results (Supplementary Tables S2--S3, S7) therefore answer distinct
questions and are not merged into one performance ranking.

`debias_2x2.py` crosses in-sample/OOF fitting with lambda=0 OLS and
lambda=100 ridge on identical zero-coupling generators (D = 20..400, T = 200,
20 seeds). At D = 400, in-sample OLS reaches +1.000 and in-sample ridge +0.974,
whereas OOF OLS gives -0.010 and OOF ridge -0.018, confirming that removal of
the sqrt(D/T) inflation is driven by out-of-fold fitting rather than ridge
shrinkage. `loo_pca_and_pk_diag.py` refits the 60-d PCA after excluding each
target subject: mean primary BPCE drops from +0.182 to +0.096 and the ROR
association attenuates from r = -0.529 (p = 0.0164; BH q = 0.0211, Holm
p = 0.0665) to r = -0.465 (p = 0.0389; BH q = 0.0437, Holm p = 0.0777) with
score agreement r = 0.852, so participant-level inference is conditional on the
shared representation. The same script diagnoses the FC+PK discrepancy (paired
MSE worsens in 19/20 subjects while ROR strengthens from -0.294 to -0.669:
amplitude perturbation with participant reordering, descriptive r = -0.805
between MSE change and coupling change, reported without an inferential p value
because both quantities derive from the same OOF predictions) and provides
descriptive BH/Holm corrections for the exploratory primary-protocol ROR and
paired-MSE families. `export_scores.py` writes
`supplementary/per_subject_scores.csv` for independent recomputation.

The core contribution is not a new prediction algorithm but a
fold-protocol- and shared-basis-dependent single-subject neural--physiological
coupling estimand plus a layered, falsifiable bias-audit workflow that
quantifies residual bias.
Theory (Properties 1--2) is explicitly presented as conditional theoretical
references: dimensional inflation of unpenalized in-sample OLS, an
expectation-level bias--variance decomposition under idealized
independent-window assumptions, and an exact out-of-fold R^2--Pearson algebraic
identity, not a proved convergence rate for the actual lambda=100,
overlapping-window, shared-PCA estimator. The manuscript is split into a
Technical Notes main text (5 tables, 2 figures) and supplementary material
carrying the legacy random-fold tables, step-by-step derivations, and the
exploratory clinical suites.

The Dataset-2 result (0.705 +/- 0.178 under blocked-plus-gap folds, 26/26
positive) uses a 450-ROI feature space rather than the discovery main analysis'
148 finite columns (of a 156-ROI atlas) and therefore supports protocol
reproducibility on an independent pipeline and subjects only: cross-cohort
calibration, individual-order transfer, and ROR outcome replication are not
established. A significant one-sample t test or sign-flip permutation on
positive scores tests sign consistency only, not an unbiased or calibrated
estimator. Standalone 300-dpi figure files matching main-text Figures 1--2 are
included in `figs/figure1.png` and `figs/figure2.png`.
