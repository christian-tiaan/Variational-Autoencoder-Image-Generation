# Unified Variational Denoising Autoencoder

A single PyTorch model that combines the two ideas explored in the source projects:

- **Denoising:** reconstruct a clean image from a Gaussian-noise-corrupted input.
- **Variational generation:** learn a regularized latent distribution and generate new images by sampling it.

The unified architecture uses one convolutional encoder, mean/log-variance latent heads, the reparameterization trick, and one convolutional decoder. It supports both MNIST digits and Fashion-MNIST clothing images (28×28 grayscale).



### Multi-layer browser composition

The browser layer composer accepts multiple transparent PNG layers over the selected original image. Select a layer in the stack to drag it on the preview or adjust its source-pixel X/Y coordinates. The stack supports visibility toggling, moving layers up/down (stack order), and deleting layers. **Preview layer placement** exports the visible stack as a full-resolution PNG in the browser; it does not resize the source image. This composition step is client-side and does not require the API's single-layer `/image/compose-layer` endpoint. Layer PNGs remain separate until export. The current layer editor is a manual compositor, not semantic object recognition or automatic template decomposition.
## Model

```text
Clean image ── add Gaussian noise ──┐
                                   ▼
                              Shared encoder
                                   │
                              μ and log σ²
                                   │
                         Reparameterization
                                   │
                              Latent vector z
                                   │
                              Shared decoder
                                   │
                         Reconstructed clean image

Random z ~ N(0, I) ─────────── Shared decoder ── Generated image
```

The training objective is the negative ELBO with a denoising target:

`BCE(reconstruction, clean_image) + beta * KL(q(z|noisy_image) || N(0,I))`

This combines the denoising reconstruction target with the VAE latent regularization. The unified model has now been trained on Fashion-MNIST and its checkpoint is published in the `fashion-mnist-model` GitHub release. The five-epoch CPU training workflow completed and the checkpoint is used by the live FastAPI inference service. The repository's original comparison figures remain reference outputs from the source experiments; they are not claimed as results of the unified model. Controlled comparisons and broader benchmark studies remain separate experiments and should be run before making performance claims.

## Repository contents

- `unified_autoencoder.py` — shared model, data loading, training, evaluation, denoising, and generation.
- `unified_autoencoder_experiment.ipynb` — guided end-to-end notebook for training, denoising, reconstruction, latent-space projection, interpolation, and generation.
- `vae_fashion_mnist.ipynb` — original Fashion-MNIST VAE experiment.
- `reference_notebooks/denoising_autoencoder_mnist.ipynb` — original MNIST denoising experiment.
- `assets/denoising/` — denoising experiment visualizations.
- Root-level VAE visualizations — original VAE experiment outputs.

## Requirements

Python 3.10+ is recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the unified model

Fashion-MNIST (default):

```bash
python unified_autoencoder.py --dataset fashion --epochs 15
```

MNIST digits:

```bash
python unified_autoencoder.py --dataset mnist --epochs 10 --noise-sigma 0.4
```

The dataset is downloaded automatically by torchvision. The script selects CUDA when available unless `--cpu` is supplied. Training uses the fixed train/validation split, validation-based best-checkpoint selection, ReduceLROnPlateau learning-rate scheduling, and early stopping. The best checkpoint is restored before held-out test evaluation. Model weights, training history, and preview images are written to `outputs/`.

Useful training controls include `--patience`, `--min-delta`, `--scheduler-patience`, `--lr-factor`, `--validation-noise-seed`, and `--test-noise-seed`.



## Compare the original denoising approach with the unified model

Run a controlled MNIST comparison:

```bash
python compare_autoencoders.py --epochs 10 --noise-sigma 0.4
```

The script trains two models from scratch:

1. **Deterministic baseline:** mirrors the original denoising notebook's convolutional architecture, 64-dimensional bottleneck, and MSE objective.
2. **Unified variational model:** uses the shared encoder/decoder with a 16-dimensional probabilistic latent space and BCE + KL objective.

Both models use the same 55,000-image MNIST training split and the same fixed validation/test corruption protocols. Each model has its own validation objective, learning-rate scheduler, early-stopping state, and best-validation checkpoint. The best checkpoint for each model is restored before the held-out test metrics are calculated. The script reports held-out MSE, MAE, and PSNR, best epochs, parameter counts, and saves model checkpoints and comparison previews.

Outputs are written to `comparison/`:

- `model_comparison_metrics.csv`
- `training_history.csv`
- `model_comparison_preview.png`
- `deterministic_baseline.pth`
- `variational_model.pth`

The training objectives differ, so compare the held-out image metrics rather than the raw training objectives. This comparison script has been committed but not executed; there are no measured results yet. The original notebook's saved results are not reused as if they came from this controlled run.

## Quantitative denoising evaluation

After training the unified model and saving a checkpoint, evaluate it against the held-out test set:

```bash
python evaluate_denoising.py --checkpoint outputs/variational_denoising_autoencoder.pth
```

The evaluator compares the noisy input and denoised prediction against the same clean target using per-image MSE, MAE, and PSNR. It writes:

- `evaluation/denoising_metrics.csv` — one row per test image.
- `evaluation/denoising_summary.txt` — dataset-level average metrics.
- `evaluation/denoising_evaluation_preview.png` — clean, noisy, and denoised examples.

Use `--noise-sigma` to match the corruption level used in training. The script defaults to the dataset recorded in the checkpoint; override it with `--dataset mnist` or `--dataset fashion`. Metrics are meaningful only when comparing models on the same test set, noise level, and preprocessing. This evaluator has been added as source code but has not yet been run; no performance result is claimed.

## Use the model

```python
import torch
from unified_autoencoder import VariationalDenoisingAutoencoder, add_gaussian_noise

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load(
    "outputs/variational_denoising_autoencoder.pth",
    map_location=device,
    weights_only=True,
)
model = VariationalDenoisingAutoencoder(checkpoint["latent_dim"]).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Denoise a batch of [0, 1] grayscale images with shape [N, 1, 28, 28].
noisy_images = add_gaussian_noise(clean_images, sigma=0.4)
clean_predictions = model.denoise(noisy_images)

# Generate new images from the learned prior.
new_images = model.generate(count=64, device=device)
```

## Important interpretation

The original denoising experiment used MNIST and a deterministic 64-dimensional bottleneck with MSE loss. The original VAE experiment used Fashion-MNIST and a 16-dimensional probabilistic bottleneck with BCE + KL loss. The unified implementation is a new variational denoising objective; its performance must be measured independently after training. Do not compare its future scores directly with either source experiment without matching dataset, corruption, preprocessing, and evaluation protocol.

## Source projects

- [Variational Autoencoder Image Generation](https://github.com/christian-tiaan/Variational-Autoencoder-Image-Generation) — original VAE notebook and Fashion-MNIST visualizations.
- [Image Denoising Autoencoder](https://github.com/zakir-maswani/Image-Denoising-Autoencoder) — original MNIST denoising notebook and visualizations.

The source notebooks and figures are preserved as references. Check the upstream license files and attribution requirements before redistribution; no separate license file is added here.

## Technology

PyTorch · torchvision · NumPy · Matplotlib · Jupyter


## Generate a comparison report

After the controlled experiment has completed, create a report from its measured CSV outputs:

```bash
python generate_comparison_report.py
```

The report generator reads `comparison/model_comparison_metrics.csv` and the optional `comparison/training_history.csv`. It creates:

- `comparison/report/model_comparison_report.md` — metrics, percentage differences, interpretation, and limitations.
- `comparison/report/model_comparison_report.html` — browser-friendly report.
- `comparison/report/model_comparison_metrics.png` — MSE, MAE, and PSNR chart.
- `comparison/report/training_history.png` — deterministic-model training curve, when history data is available.

The generator refuses to invent results or proceed without the required metrics CSV. Run the comparison first. It uses the CSV values as supplied and notes that the models optimize different training objectives; repeat experiments with multiple random seeds before making strong claims.


## Multi-seed reproducibility experiment

For a more robust comparison, run both architectures across multiple random seeds:

```bash
python multi_seed_comparison.py --seeds 11 22 33 --epochs 10
```

The runner executes the controlled comparison once per seed and aggregates measured test metrics. By default:

- The train/validation split is held constant with `--split-seed 42`.
- Model initialization and training data order vary with each experiment seed.
- The test corruption is held constant by the comparison script's fixed test-noise seed.
- Each run writes its own CSV, preview, and checkpoints under `comparison/multi_seed/seed_<seed>/`.

The aggregate outputs are:

- `comparison/multi_seed/multi_seed_summary.csv` — mean and sample standard deviation for MSE, MAE, and PSNR for each model.
- `comparison/multi_seed/multi_seed_summary.md` — readable summary and mean differences between the unified and deterministic models.

At least two unique seeds are required. You can pass `--cpu` to force CPU execution, or adjust `--batch-size`, `--noise-sigma`, `--beta`, `--data-dir`, and `--output-dir`.

The summary reports descriptive variation across runs, not a formal statistical significance test. Both models share the same data split and test corruption within each run, but their training objectives remain different. This experiment runner and its aggregation tests are committed source code; the runs have not been executed and no multi-seed results are available yet.


## VAE ablation study

Run a small factorial experiment to study the effect of latent dimension, Gaussian noise strength, and KL weight:

```bash
python ablation_study.py
```

Default grid:

- Latent dimensions: 8 and 16
- Noise standard deviations: 0.2 and 0.4
- KL weights (beta): 0.1 and 1.0
- Random seeds: 11 and 22
- Epochs per run: 5

This default grid contains 8 configurations and 16 paired model-training runs. Each configuration trains the deterministic reference model and the unified VAE for each seed, using the same data split and fixed test corruption. The deterministic baseline is retrained for each configuration, so compare it only within the matching noise level; its own latent dimension remains fixed by `--baseline-latent-dim`.

The outputs are written to `comparison/ablation/`:

- `ablation_summary.csv` — mean and sample standard deviation of test MSE, MAE, and PSNR by configuration and model.
- `ablation_summary.md` — readable results table and interpretation cautions.
- A separate folder for each configuration and seed, containing the original comparison CSV, preview, and checkpoints.

Customize the grid with `--latent-dims`, `--noise-levels`, `--betas`, and `--seeds`. For example:

```bash
python ablation_study.py --latent-dims 8 16 32 --noise-levels 0.2 0.4 0.6 --betas 0.1 0.5 1.0 --seeds 11 22 33 --epochs 10
```

The expanded example runs 27 configurations across three seeds (81 paired comparisons), so it can require substantial compute time. Use `--cpu` to force CPU execution; CUDA is selected automatically when available otherwise. The ablation runner and tests are source code only and have not been executed. No best configuration or performance claim is made until the experiment produces measured results.


## Validation-driven training controls

Both the standalone unified-model trainer and the controlled comparison now use validation-based model selection:

- A fixed 5,000-image validation subset is kept separate from the 55,000-image training subset.
- Validation corruption is reproducible through a dedicated noise seed.
- The best model state is saved whenever its validation objective improves by at least `--min-delta`.
- `ReduceLROnPlateau` lowers the learning rate when validation stops improving.
- Early stopping ends training after the configured number of consecutive non-improving epochs.
- The best validation checkpoint is restored before held-out test evaluation.
- Training history records train/validation objectives and learning rates.

For the controlled comparison, the deterministic model is selected using validation MSE and the VAE using its validation BCE-plus-KL objective. These different objectives are not directly comparable; final model comparison uses the same held-out image metrics.

Example:

```bash
python compare_autoencoders.py --epochs 20 --patience 4 --scheduler-patience 2 --lr-factor 0.5
python unified_autoencoder.py --dataset fashion --epochs 30 --patience 5 --scheduler-patience 2
```

Validation and test noise use separate fixed seeds by default. The test set is not used for checkpoint selection. The updated training scripts are committed but have not been executed in this repository, so no training or performance result is claimed.


## Latent-space and reconstruction diagnostics

After training the unified VAE, inspect its learned latent representation and reconstruction behaviour:

```bash
python latent_diagnostics.py --checkpoint outputs/variational_denoising_autoencoder.pth
```

The script uses the held-out test split and the checkpoint's recorded dataset by default. It does not retrain or update model weights. Outputs are saved under `evaluation/latent_diagnostics/`:

- `latent_dimension_statistics.csv` — posterior mean, standard deviation, posterior variance, mean KL contribution, and a clearly defined active-unit indicator for each latent dimension.
- `latent_pca_coordinates.csv` and `latent_pca.png` — two-dimensional PCA projection of posterior means, colored by dataset class.
- `mean_absolute_pixel_error.csv` and `mean_squared_pixel_error.csv` — full-test-set spatial error maps.
- `reconstruction_error_maps.png` — heatmaps showing where reconstruction errors concentrate.
- `clean_vs_reconstruction.png` — clean and reconstructed test examples.
- `latent_diagnostics_summary.txt` — dataset size, active-unit count, KL summary, PCA variance, and average pixel errors.

Use `--noise-sigma` and `--noise-seed` to reproduce the corruption protocol used by a training or comparison run. For example:

```bash
python latent_diagnostics.py --checkpoint outputs/variational_denoising_autoencoder.pth --noise-sigma 0.4 --noise-seed 123
```

Interpretation cautions: PCA is a visualization, not a generative-quality metric. The active-unit threshold (posterior-mean variance greater than 0.01) is a diagnostic convention, not a universal definition of useful dimensions. Pixel error maps aggregate over the entire held-out test set, not only the displayed preview examples. This diagnostics script and its unit tests are committed source code; they have not been executed and no diagnostic values are available yet.


## Noise robustness evaluation

Evaluate a trained checkpoint across multiple Gaussian corruption strengths without retraining:

```bash
python noise_robustness.py --checkpoint outputs/variational_denoising_autoencoder.pth
```

By default, the evaluator tests noise standard deviations 0.1 through 0.6. It reports held-out MSE, MAE, and PSNR for each dataset class, alongside a noisy-input reference. The same seeded underlying noise draws are scaled across levels to make the sweep more comparable.

Outputs are saved under `evaluation/noise_robustness/`:

- `noise_robustness_metrics.csv` — per-class and noisy-input metrics at each noise level.
- `noise_robustness_curves.png` — metric curves across corruption strengths.
- `noise_robustness_summary.txt` — evaluation settings and scope.

Customize the sweep with `--noise-levels 0.1 0.25 0.5 0.75`, `--noise-seed`, and `--batch-size`. This is an inference-only evaluation; it requires an existing trained checkpoint. It does not create evidence of model robustness until the script is run and its measured outputs are reviewed.


## Image quality and generative diagnostics

After training a unified VAE checkpoint, run the inference-only image quality evaluation:

```bash
python image_quality_evaluation.py --checkpoint outputs/variational_denoising_autoencoder.pth
```

The evaluator reports local-window SSIM for denoised test images, broken down by dataset class. It also samples from the learned prior, calculates descriptive sample-diversity statistics, and decodes linear interpolation paths between class-mean posterior embeddings.

Outputs are saved under `evaluation/image_quality/`:

- `ssim_by_class.csv` and `ssim_by_class.png` — class-level SSIM averages and standard deviations.
- `prior_generated_samples.png` — samples decoded from the standard-normal prior.
- `class_centroid_interpolations.png` — latent paths between class posterior centroids.
- `clean_reconstruction_ssim_preview.png` — clean and reconstructed examples.
- `image_quality_summary.txt` — evaluation settings, SSIM, and sample-diversity statistics.

SSIM is a structural reconstruction metric, not a measure of generative distribution fidelity. Pixel-space diversity is descriptive and cannot establish perceptual quality, novelty, or absence of mode collapse. Class-centroid paths are diagnostic visualizations, not class-conditional generation because the model is not conditioned on labels. This script requires a trained checkpoint and has not been executed; no scores or quality claims are available yet.

## Unified research dashboard

Build a single browser-friendly overview of available experiment outputs:

```bash
python generate_research_dashboard.py
```

The reporting-only script reads existing CSV artifacts from the controlled comparison, training history, multi-seed comparison, ablation study, denoising evaluation, noise robustness sweep, image-quality evaluation, and latent diagnostics. It also discovers existing PNG/JPEG/WebP artifacts in the known output folders.

Generated files:

- `research_dashboard/index.html` — browser-friendly dashboard.
- `research_dashboard/research_dashboard.md` — Markdown research summary.

Use `--root-dir` to select a repository checkout and `--output-dir` to change the output folder. The dashboard uses only Python's standard library; it does not train models or recompute metrics. Missing, empty, or malformed result files are marked unavailable rather than replaced with fabricated values. CSV previews are bounded to 200 rows, and CSV-derived HTML text is escaped.

This dashboard is a reporting layer, not evidence that any experiment has been executed. Run the corresponding experiment scripts with a trained checkpoint to populate its sections. Existing caveats about differing training objectives and interpretation of SSIM, latent projections, and sample diversity continue to apply.


## Experiment configuration and provenance tracking

Every completed run of `compare_autoencoders.py` now writes `experiment_metadata.json` beside its metrics, history, preview, and checkpoints. The record includes:

- Dataset name, image dimensions, and train/validation/test split sizes.
- All command-line settings, including epochs, batch size, learning rate, latent dimensions, noise level, beta, and early-stopping controls.
- Model initialization, split, validation-noise, and test-noise seeds.
- Runtime device, parameter counts, and best validation epochs.
- The measured test metric rows from that run.

The multi-seed and ablation runners invoke the same comparison script for each run, so each seed/configuration folder receives its own metadata file. The research dashboard discovers these records under `comparison/` and displays a compact configuration summary. Metadata is provenance, not a substitute for the original CSV metrics or a claim that an experiment ran successfully.


## Automated experiment result analysis

After multi-seed and/or ablation result files have been generated, run:

```bash
python analyze_experiment_results.py
```

The standard-library analysis tool reads:

- `comparison/multi_seed/multi_seed_summary.csv`
- `comparison/ablation/ablation_summary.csv`

It writes `comparison/analysis/experiment_analysis.json`, `experiment_analysis.md`, and `experiment_analysis.html`. The report compares held-out MSE, MAE, and PSNR means; retains sample standard deviations; pairs ablation configurations only when latent dimension, noise level, and beta match; and identifies the VAE Pareto front across those three metrics.

A configuration is eligible for the Pareto-front summary only when its paired VAE and deterministic rows each represent at least two runs. Single-run or incomplete results may be shown as preliminary comparisons but are not treated as robust multi-seed evidence. The analysis does not run significance tests, infer missing results, or claim a universal winner. The dashboard links to the generated analysis reports when present.

The deterministic model and VAE use different training objectives, so interpret the held-out metrics as image-quality comparisons under the documented evaluation protocol, not as a comparison of training-loss values.

## Experiment fingerprints and artifact provenance

Every controlled comparison now records a reproducibility manifest in `experiment_metadata.json`. The manifest includes:

- A SHA-256 configuration fingerprint generated from stable experiment settings. Output and data-directory paths, preview count, and the CPU-selection flag are excluded so relocating an otherwise identical run does not change its configuration fingerprint.
- SHA-256 hashes and file sizes for available MNIST raw dataset files.
- SHA-256 hashes and file sizes for the saved deterministic and variational checkpoints.
- Python and installed package versions, execution device, and the source revision when supplied by the runtime as `GITHUB_SHA`.
- Existing random seeds, model settings, parameter counts, best validation epochs, and measured held-out metrics.

Dataset hashes are marked unavailable if the MNIST raw files are not present when metadata is created. A missing source revision is recorded as unavailable rather than guessed. The configuration fingerprint identifies settings, not the complete software environment; use the recorded package versions and source revision alongside it when comparing runs. Checkpoint and dataset hashes identify exact files, but do not by themselves guarantee bitwise reproducibility across different hardware or nondeterministic kernels.

The research dashboard displays a shortened configuration fingerprint, source revision, and count of hashed dataset files for each recorded run.

## Paired statistical uncertainty analysis

After a multi-seed experiment has completed, calculate paired bootstrap confidence intervals:

```bash
python statistical_analysis.py --root-dir comparison/multi_seed
```

The analyzer reads each seed's original `seed_<id>/model_comparison_metrics.csv`, preserving the deterministic/VAE pairing within each seed. It bootstraps the seed-level VAE-minus-baseline differences for MSE, MAE, and PSNR; reports the mean and median paired difference, sample standard deviation, percentile confidence interval, and paired Cohen's dz; and writes:

- `comparison/statistical_analysis/paired_statistical_analysis.csv`
- `comparison/statistical_analysis/paired_statistical_analysis.json`
- `comparison/statistical_analysis/paired_statistical_analysis.md`

Use `--seeds 11 22 33` to select explicit completed seed folders, `--resamples` to change the bootstrap resample count (default 10,000), `--confidence` to change the interval level (default 0.95), and `--bootstrap-seed` to make the resampling reproducible. At least two complete paired seeds are required. Missing per-seed CSVs or invalid metrics cause a clear error rather than being inferred from summary means.

The bootstrap resampling unit is the independent seed-level paired difference, not each test image. With only two or three seeds, confidence intervals are necessarily coarse and should be treated as exploratory; collect more independent seeds for more stable uncertainty estimates. A confidence interval containing zero does not prove equivalence, and one excluding zero does not establish practical importance. Cohen's dz is descriptive and is unavailable when the paired differences have zero sample standard deviation. These analyses do not claim a universal winner, and the two models still use different training objectives.

## Paired ablation uncertainty analysis

After completing an ablation study with at least two matched seeds per configuration, run:

```bash
python ablation_statistical_analysis.py --root-dir comparison/ablation
```

The analyzer reads individual `latent_<dim>_noise_<sigma>_beta_<beta>_seed_<seed>/model_comparison_metrics.csv` files instead of relying on aggregate means and standard deviations. It reports paired VAE-minus-deterministic differences and bootstrap confidence intervals for MSE, MAE, and PSNR within each configuration. It also reports paired VAE factor-level contrasts for adjacent sorted latent-dimension, noise, and beta levels, matching the other factors and seed, plus paired Cohen's dz when defined.

Outputs are written to `comparison/ablation/statistical_analysis/`: JSON and Markdown reports, a per-configuration CSV, and a factor-contrast CSV. Configurations with fewer than two seed pairs and factor contrasts with fewer than two matched seeds are omitted. Use `--resamples`, `--confidence`, and `--bootstrap-seed` to control the reproducible percentile bootstrap.

Intervals resample seed-level paired differences, not individual test images. With small seed counts they are coarse and exploratory. Factor contrasts describe the measured configurations and do not establish causality, statistical certainty, or a universally optimal hyperparameter. A CI including zero is not proof of equivalence; a CI excluding zero is not proof of practical importance.

## Validation-only hyperparameter search

The controlled comparison now writes `validation_metrics.csv` after restoring each model's best validation checkpoint. This file contains deterministic and VAE image metrics on the validation split, using the same seeded corruption protocol. The held-out test metrics remain in the separate `model_comparison_metrics.csv`.

Run a reproducible random search over a finite candidate grid:

```bash
python hyperparameter_search.py --trials 6 --seeds 11 22 --epochs 5
```

By default, the search samples six unique configurations from latent dimensions 8/16/32, noise levels 0.2/0.4, and beta values 0.1/0.5/1.0. It evaluates each candidate across two seeds and ranks configurations by mean VAE validation MSE, using validation MAE and PSNR as tie-breakers. Configure the candidate lists, trial count, seeds, epochs, batch size, CPU mode, and output directory through command-line arguments.

Outputs are written to `comparison/hyperparameter_search/`:

- `validation_search_runs.csv` — individual candidate/seed validation metrics.
- `validation_search_summary.csv` — ranked candidate means and sample standard deviations.
- `validation_search_report.json` and `validation_search_report.md` — selected validation configuration, ranking, settings, and limitations.
- Each candidate/seed subfolder contains its own comparison artifacts and provenance metadata.

The search reads only `validation_metrics.csv` for ranking; it never reads test metrics. It is a deterministic random search without replacement, not Bayesian optimization, and it cannot guarantee a global optimum. Validation performance is used for selection, so the winning validation score is not an unbiased final estimate. Rerun leading candidates with more seeds, then evaluate the selected configuration on the held-out test set once for final reporting. Small search budgets and seed counts make the ranking exploratory.


## Final candidate evaluation (after validation selection)

Hyperparameter tuning now uses strict test-set isolation. During the search, `hyperparameter_search.py` passes `--skip-test-evaluation` to the comparison runner. In this mode, the test split is not loaded, evaluated, or used to create test metrics. Per-run metadata records `test_evaluation_status: skipped`.

After the validation search finishes, perform a separate final evaluation of the selected configuration:

```bash
python final_candidate_evaluation.py --search-dir comparison/hyperparameter_search --seeds 101 202 303 --epochs 10
```

This reads the best validation-ranked configuration, trains fresh final models with the specified seeds, restores each model's best validation checkpoint, and then evaluates on the held-out test split. The configuration is not changed based on test results. Outputs are saved under `comparison/final_candidate_evaluation/`:

- `final_test_metrics_by_seed.csv` — measured test metrics for every final seed and model.
- `final_test_metrics_summary.csv` — mean and sample standard deviation across final training seeds.
- `final_evaluation_report.json` and `final_evaluation_report.md` — selected configuration, test results, and evaluation protocol.
- A separate run folder per seed contains checkpoints, previews, metadata, and comparison metrics.

The default final seeds (101, 202, 303) are distinct from the default tuning seeds (11, 22). Use at least three final seeds where compute permits. These results estimate performance for the selected configuration on this dataset and corruption protocol; they do not establish universal superiority or cover other datasets/noise distributions. Do not change hyperparameters after inspecting test results and continue to call the same test set a final holdout.


## Paired uncertainty analysis for the final candidate

After the final held-out evaluation has completed across at least two seeds, run:

```bash
python final_candidate_statistics.py
```

This compares the VAE and deterministic baseline on matching final training seeds. It calculates VAE-minus-baseline differences for MSE, MAE, and PSNR, sample standard deviations, percentile-bootstrap confidence intervals, and paired Cohen's dz where defined. Negative MSE/MAE differences and positive PSNR differences favour the VAE.

Outputs are written to `comparison/final_candidate_evaluation/statistical_analysis/`:

- `paired_test_differences.csv`
- `paired_test_differences.json`
- `paired_test_differences.md`

The bootstrap resamples paired training seeds, not individual test images. Small seed counts produce unstable intervals. This is a post-selection analysis only; it does not alter hyperparameters or convert the test set into tuning data. It cannot establish universal superiority.


## Evidence-based model card

Generate Markdown and HTML model cards from available experiment provenance and final measured test metrics:

```bash
python generate_model_card.py
```

Outputs are written to `model_card/`:

- `MODEL_CARD.md` — model details, intended/out-of-scope use, dataset, architecture, evaluation, limitations, ethical considerations, and provenance.
- `MODEL_CARD.html` — readable HTML copy.
- `model_card_status.json` — indicates whether final test metrics were available.

The generator reads existing `experiment_metadata.json`, the validation search report, and final-candidate evaluation artifacts. It does not train, execute tests, or calculate new model metrics. If final held-out results are absent, the card says they are unavailable rather than inventing values. Regenerate after final evaluation and review all claims before publishing.


## Versioned release preparation

After completing the validation-only hyperparameter search, final multi-seed held-out evaluation, paired uncertainty analysis, and model-card generation, prepare a release bundle:

```bash
python prepare_release.py --version 0.1.0
```

The release utility checks for the model card, final evaluation report, per-seed held-out metrics, final test summary, and paired statistical report. It then performs a deeper audit before creating a ZIP:

- Recomputes each final VAE checkpoint's SHA-256 and byte size and compares them with that seed's experiment metadata.
- Loads each checkpoint with PyTorch's restricted `weights_only=True` mode.
- Checks checkpoint parameter names and tensor shapes against the current `VariationalDenoisingAutoencoder` architecture.
- Checks the checkpoint header, latent dimension, beta, noise level, dataset, selected validation configuration, split seed, test-noise seed, and final seed list against the final report and provenance metadata.
- Checks that per-seed test metric rows cover the reported final seeds and contain finite metric values.

Any missing file or failed audit prevents ZIP creation and is recorded in `RELEASE_READINESS.json` and `RELEASE_CHECKLIST.md`. The audit requires the repository's PyTorch dependencies and does not retrain or evaluate the model.

For a checklist-only preflight while experiments are incomplete:

```bash
python prepare_release.py --version 0.1.0 --allow-incomplete
```

Successful packaging creates `release/unified-autoencoder-0.1.0.zip`, `RELEASE_MANIFEST.json` (SHA-256 and byte size for each included artifact), `RELEASE_CHECKLIST.md`, and `RELEASE_READINESS.json`. The archive includes evaluation evidence, model card, metadata, and final VAE checkpoints. It does not include training data.

A passing file check is not scientific or legal approval. Manually review the model card, source revision, checkpoint-to-report correspondence, dependency versions, dataset/artifact redistribution permissions, license, and archive contents before publishing. This script does not train, evaluate, or publish a GitHub Release.


## Arbitrary uploaded RGB images

The Fashion-MNIST model above is a grayscale clothing-image research model; it is not suitable for editing arbitrary user images. A separate RGB experiment and source-preserving image editor are being developed on the `feature/rgb-image-to-image-variations` branch.

The image editor adds:
- `POST /image/analyze`: accepts PNG, JPEG, WEBP, or BMP uploads and returns original dimensions plus a dominant RGB colour palette.
- `POST /image/edit?preset=natural|vivid|warm|cool|bright|crisp`: returns a full-colour PNG with the original dimensions and composition retained.
- Browser upload, preview, palette extraction, preset selection, and edited-image download controls.

The preset endpoint performs deterministic image adjustments, not generative AI editing. Additional source-image tools are available on this branch: `POST /image/extract-text` uses Tesseract OCR to return editable text regions and pixel bounding boxes; `POST /image/replace-text` inpaints selected text boxes with OpenCV and draws replacement text; and `POST /image/segment` creates an approximate transparent foreground cutout with GrabCut. The browser UI exposes OCR, text editing, foreground extraction, and downloads. It also supports dominant-colour replacement and manual rectangular region removal using OpenCV inpainting; the latter is user-directed cleanup, not automatic object detection. Text replacement estimates the background and redraws text, so it does not preserve the original font, kerning, shadows, or complex textures exactly. GrabCut is an approximate single-subject segmentation method, not semantic object recognition.

The experimental RGB VAE is trained separately on CIFAR-10 at 32×32 RGB. It can demonstrate learned colour-image samples and latent variations, but its low resolution and training domain do not make it a general-purpose editor for every uploaded image. It must not be presented as such or replace the production Fashion-MNIST model until its quality and compatibility are independently validated.

### First RGB training result (20 December 2026)

The 30-epoch CPU training run completed successfully on CIFAR-10 using a 128-dimensional latent space. The best recorded validation objective was **0.0573035 at epoch 30**. The run exported the checkpoint, epoch metrics, generated samples, reconstructions, and a latent-variation preview as the GitHub Actions artifact [rgb-image-vae-full-color-results](https://github.com/christian-tiaan/Variational-Autoencoder-Image-Generation/actions/runs/50579303294).

Visual inspection of the exported PNGs shows that generated samples and reconstructions remain soft and blurry at 32×32. This is a successful training execution, not evidence of production-quality image generation. The file `uploaded_image_variations_demo.png` currently uses a held-out CIFAR-10 validation example; it is **not** a test on a real user upload. Do not describe this model as a general arbitrary-image editor or claim that it can preserve and edit arbitrary user content.

The RGB upload/editor endpoints are a separate computer-vision and deterministic image-editing feature, not a learned high-resolution generative editor. Automatic logo identification, editable layer/template decomposition, semantic object recognition, precise object replacement, and high-resolution generative editing remain unimplemented. Keep the experiment separate from the live Fashion-MNIST service until a suitable high-resolution model and end-to-end quality tests demonstrate the required results.

## RGB upload editing API

The experimental RGB image editor accepts PNG, JPEG, WEBP, and BMP uploads up to 5 MB and 20 megapixels. These source-preserving tools are separate from the Fashion-MNIST VAE and do not use the VAE to regenerate arbitrary uploaded content.

- `POST /image/analyze` extracts dimensions and a dominant colour palette.
- `POST /image/replace-color` replaces a palette colour globally. To limit replacement to a manually selected rectangle, send all four optional form fields: `x`, `y`, `width`, and `height`. Coordinates use the uploaded image's pixel space. Partial rectangle coordinates are rejected.
- The browser editor exposes the rectangle-scoped option after a selection is made. Turn it off to apply the colour replacement globally.

Colour matching is based on RGB distance and tolerance, not object identity. A selected rectangle may still contain multiple objects or background areas, so inspect the result. The operation preserves the original canvas dimensions and leaves pixels outside a supplied rectangle unchanged.


### Exporting approximate editable colour layers

- `POST /image/extract-layers` accepts an uploaded image and an optional `clusters` value from 2 through 16. It returns a ZIP archive.
- The archive contains `layer_index.png`, a labelled contact sheet for visual inspection; individual `layer_XX.png` transparent RGBA crops; and `manifest.json`.
- Each manifest entry records its pixel-space crop bounds, normalized canvas bounds, cluster ID, average colour, pixel area, and coverage ratio. Use the normalized bounds to place the transparent crop back onto a canvas with the original width and height.
- The contact sheet is only an index; it is not a flattened reconstruction. The transparent PNGs are the actual extracted layers.
- Extraction uses Lab colour clustering and connected components. It may split one object into multiple pieces or group unrelated objects with similar colours. It does not identify logos, text, people, or objects semantically.

### User-guided foreground refinement

- `POST /image/segment-selected` accepts the required rectangle fields `x`, `y`, `width`, and `height`, plus optional `foreground_points` and `background_points` form fields.
- Each guide field is a JSON array of source-image pixel coordinates, for example `[[120, 90], [135, 102]]`. Foreground points mark pixels that must belong to the subject; background points mark pixels that must remain transparent.
- Add a few points inside the subject and on clear background areas to refine GrabCut's estimate when the rectangle alone is insufficient. Each list is limited to 500 points and all coordinates must be inside the uploaded image.
- The brush guides are hard foreground/background hints for classical GrabCut. They are not semantic labels, and complex edges, hair, transparency, or similar-coloured subject/background regions may still need manual cleanup.


### Positioning extracted transparent layers in the browser

The image editor includes a layer placement preview. Upload the original image, then choose one of the transparent `layer_XX.png` files from the layer-extraction ZIP. Drag the outlined layer over the preview to choose its position, or enter the original-canvas pixel coordinates in the X and Y fields. The preview is scaled to fit the browser, but the coordinates sent to `POST /image/compose-layer` are source-image pixels and the returned PNG retains the original image dimensions.

The endpoint accepts the original image, a transparent RGBA PNG layer, and non-negative `x`/`y` placement coordinates. It rejects non-PNG layer uploads and placements that extend beyond the original canvas. This is a manual compositing tool: it does not automatically identify objects or reconstruct hidden image content. Use the layer's `x` and `y` values from `manifest.json` to restore its extracted position before making adjustments.
