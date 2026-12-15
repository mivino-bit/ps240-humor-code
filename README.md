# Code for "Can models predict how funny people find an image?"

Daniel Rosario and Vincent Honrubia. Final project for PHYSICS/NEURO 240 (Harvard, Fall 2026).

This folder holds all the code behind the report, the ratings each model gave to each test image, and the result files the report's tables and figures are built from. The numbers in the report's tables come from the files in `report-analysis/out/tables/` (Table 4, how each model was asked, is typed in).

**Opus 5.5 was rerun on Dec 14, 2026, and the report uses only that run.** It was asked the same way as the GPT models: the same instruction word for word, one image per call, no examples, and the same prepared image files as the GPT second runs. The calls went through the Claude Code command-line tool (model `claude-opus-5-5`, effort medium, the tool's default system prompt replaced by an empty one, no tools, no connectors). Like Codex, the tool still adds some text of its own before each request: a one-line identity statement, account and computer details, and the signed-in user's general preferences file (CLAUDE.md); none of it is about images or humor. A repeat of the 706 test images in Claude Code's safe mode, which leaves the preferences file out (`run_claude_via_cli.py test 8 safe`, files with `_safemode` in their names), gave r 0.585 and RMSE 1.669, against 0.580 and 1.703 for the main run; the two runs' ratings correlate at 0.94 (report Appendix D.4). The report's numbers use the main run. The script is `all-models/run_claude_via_cli.py`, the ratings are in `all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_test.csv` (706 test images) and `..._cli_fade.csv` (66 faded images), and the raw answers are in `all-models/claude-cli-work/`. All 706 test images and all 66 faded images got a rating. The main run's log keeps only the first 200 characters of each reply; for test images 409 and 637 the rating comes after the cut, so those two cannot be checked against the log.

An earlier, exploratory Opus 5.5 run (Dec 6) was shown 24 rated training images first and wrote a description of the joke and a yes or no with each rating. It is **not used in the report** any more. Its files are kept only as a record: the ratings in `claude-ratings/` (see `claude-ratings/README.md`) and the last result files and tables made with it in `report-analysis/out/retired_old_opus_with_examples/` and `report-analysis/out/tables/retired_old_opus_with_examples/`.

## What is in the folder

| Folder | What it holds |
|---|---|
| `daniel-repo/` | The first pipeline: image features from a frozen encoder, the ridge readout, its evaluation, and the script that asked the GPT models through the OpenAI API. |
| `all-models/` | CLIP through the same recipe, the second runs of the GPT settings through the Codex command-line tool, and the Opus 5.5 run through the Claude Code command-line tool, asked the same way as the GPT models. |
| `claude-ratings/` | The earlier Opus 5.5 run with 24 rated examples (ratings, descriptions, yes or no). No longer used in the report; kept as a record. |
| `pairs/` | The list of the 706 test images and the 301 pairs (an original and its edited copy), built from the dataset authors' files. |
| `artem-tests/` | First versions of the three tests our teaching fellow suggested (funny or not, the edited pairs, the fade-in), on SigLIP 2. |
| `report-analysis/` | Every analysis in the report, its result files (`out/*.json`), tables and figures. **Start here.** |
| `results/` and the scripts at the top level | The first pair analysis from the interim report (Nov 28). Kept as a record. |

## What is not in the folder, and why

- **The HumorDB dataset files and every photo from them.** The dataset is public and about 327 MB. Setup says where to download it, and we do not pass its photos on ourselves. Five pictures that show dataset photos are left out for the same reason: three report figures (`fig_data`, `fig_approaches`, `fig_fade_example`; `report-analysis/make_paper_figures.py` redraws them), `results/example_O16_M516` (redrawn by `pair_example.py`) and `claude-ratings/fade_in_dog.png` (redrawn by `claude-ratings/make_fade_picture.py`). Three small text files from the dataset authors' GitHub repository are included in `pairs/sources/`; they hold file names, mean ratings and the words people wrote, and no photos.
- **The image files sent to the frontier models** (`all-models/codex-work/*/images/`). They are dataset photos, resized; `all-models/run_gpt_via_codex.py` makes them again from the test file before it calls any model. The `answers.jsonl` files that are included hold only image names, ratings, replies and token counts, no images.
- **Two sets of large feature files** (about 720 MB): `all-models/features/clip_fade.npz` and `report-analysis/out/layerwise_features/`. The scripts that made them rebuild them.
- **The Python environment and the model weights.** See Setup.
- **API keys.** None is stored anywhere in the code. The API script reads `OPENAI_API_KEY` from the environment or from a file `daniel-repo/.env`, which is not included.

## Setup

We used Python 3.13 on an Apple M1 Pro laptop. No GPU is needed.

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Run every command below from the top of this folder. Scripts find their files relative to their own location, so the folder can sit anywhere.

The docstring at the top of most scripts gives its run command as `humor-interim/.venv/bin/python humor-interim/<path>`, run from the folder above. That was our working layout. Here the command is `python <path>`, run from the top of this folder.

Two scripts (`all-models/run_gpt_via_codex.py`, `report-analysis/calibration.py`) carry comments written before Daniel's per-image API ratings were added to this folder on Dec 12. The comments say those ratings are missing. They are in `daniel-repo/outputs/predictions/` and are the main GPT runs of the report.

### The dataset (needed for most scripts)

Download the three files of [HumorDB](https://huggingface.co/datasets/kreimanlab/HumorDB) (Jain, Kreiman and dos Santos Alves Feitosa, ICCV 2025; CC BY 4.0 on its dataset card) and save them under these names:

| Download | Save as | Size in bytes |
|---|---|---|
| `https://huggingface.co/datasets/kreimanlab/HumorDB/resolve/main/data/train-00000-of-00001.parquet` | `data/train.parquet` | 212,046,818 |
| `https://huggingface.co/datasets/kreimanlab/HumorDB/resolve/main/data/validation-00000-of-00001.parquet` | `data/validation.parquet` | 57,910,105 |
| `https://huggingface.co/datasets/kreimanlab/HumorDB/resolve/d08336cca09d37f95afe7a9ae2ee1f65fba45f2b/data/test-00000-of-00001.parquet` | `pairs/sources/test.parquet` | 57,264,452 |

The `data/` folder does not exist yet; create it. `pairs/make_pair_index.py` checks the test file's SHA-256.

### The image encoders (needed for four scripts)

`report-analysis/blur_control.py`, `report-analysis/layerwise.py`, `report-analysis/check_layerwise.py` and `artem-tests/fade_in_test.py` run offline and read the encoders from the local Hugging Face cache in its default place (`~/.cache/huggingface`). Download them once (about 2.2 GB):

    python -c "from huggingface_hub import snapshot_download as d; [d(m, allow_patterns=['*.json', '*.model', 'model.safetensors', 'pytorch_model.bin']) for m in ('google/siglip2-base-patch16-224', 'openai/clip-vit-base-patch32')]"

## How to run

**1. With nothing but this folder** (under a minute each). These read only the saved ratings and features:

    python report-analysis/label_separation.py
    python report-analysis/gpt_runs.py
    python report-analysis/straight_line_rater.py
    python report-analysis/calibration.py
    python report-analysis/make_paper_tables.py
    python paired_analysis.py daniel-repo/outputs/predictions/siglip2_ridge_test.csv
    (cd daniel-repo && python -m scripts.train_decoder --encoder siglip2)

`python claude-ratings/score_claude.py` also runs with this folder alone, but it scores the earlier Opus run, which the report no longer uses.

**2. With the dataset files in place** (about six minutes on our laptop). This recomputes the result files and the tables:

    for s in paper_numbers yardsticks label_separation straight_line_rater gpt_runs dataset_checks calibration within_funny ridge_curve make_paper_tables; do python report-analysis/$s.py; done

Three of the four independent checks run the same way (`python report-analysis/check_calibration.py`, `check_within_funny.py`, `check_ridge_curve.py`); each recomputes one analysis with separately written code and prints how many values agree with the saved result file. The fourth, `check_layerwise.py`, needs the feature folder that `layerwise.py` rebuilds.

**3. With the encoders as well.** `sh report-analysis/run_all.sh` runs everything in step 2 plus the blur control and the figures. `sh report-analysis/run_all.sh layers` adds the layer analysis, which encodes about 16,000 images and is slow. `python artem-tests/fade_in_test.py` takes about four minutes. `python all-models/run_clip.py` downloads the CLIP encoder itself. `daniel-repo/run_pipeline.sh` downloads the dataset and the encoder itself; it calls `python`, so activate the environment first. Both reuse the saved feature files where they exist; delete those to encode again.

**4. Steps that need an account and cannot be rerun from this folder alone.**

- The GPT ratings through the API: `cd daniel-repo && python -m scripts.zero_shot_llm --provider openai --model gpt-6.1-terra --reasoning-effort none` (add `--limit 20` for a short check, `--workers N` for parallel requests). It needs the `openai` package and an OpenAI API key.
- The second GPT runs: `python all-models/run_gpt_via_codex.py <model> <effort> <test|fade>`. It calls the Codex command-line tool inside the ChatGPT Mac app, signed in to an account.
- The Opus 5.5 ratings: `python all-models/run_claude_via_cli.py test`, then `python all-models/run_claude_via_cli.py fade`. It calls the Claude Code command-line tool (expected at `~/.local/bin/claude`), signed in to an account, once per image, with the GPT instruction (Appendix B of the report). It sends the image files that `python all-models/run_gpt_via_codex.py gpt-6.2-sol medium test` (and `fade`) prepared, so those have to be made first (see above; they are not included). `python all-models/run_claude_via_cli.py test 8 safe` makes the safe-mode check repeat.
- The earlier Opus run (no longer used) was made in sessions of the Claude desktop app, not by a script. Its ratings are in `claude-ratings/`.

Rerunning a script overwrites its saved result file. Running `all-models/analyze.py` without `features/clip_fade.npz` drops one number from `all-models/results.json` (the shuffled-rating control for CLIP), so rebuild that file with `run_clip.py` first.

## What each file does

### `report-analysis/` (the report's analyses)

| File | What it does | Needs |
|---|---|---|
| `common.py` | Shared loading code: people's ratings for the 706 test images, the funny label, which images are edited copies, the 301 pairs, the 405 scenes, and the six runs' ratings in one order. Also the scene resampling behind every interval. Imported by the other scripts. | folder only |
| `paper_numbers.py` | Main scores of each run (error, correlation, spread, funny or not by the top-half rule, correlation among funny images, edited-pair scores) with 95% intervals; dataset counts; the images on which Opus 5.5 was furthest from people. Writes `out/paper_numbers.json`. | dataset |
| `yardsticks.py` | The two predictors that never look at the image (edited copy or not; funny label only), people's comparison score, correlations inside edit groups, and each run's pair drop in units of its own spread. Writes `out/yardsticks.json`. | dataset |
| `label_separation.py` | How well each set of ratings separates funny from not-funny images (area under the ROC curve), over all test images, unedited images only and edited copies only. Writes `out/label_separation.json`. | folder only |
| `straight_line_rater.py` | Simulation: the correlation among funny images, and the step at the funny label, expected from a rater that follows funniness along one straight line. Writes `out/straight_line_rater.json`. | folder only |
| `within_funny.py` | The same question in more depth: the range-restriction formula, a noise simulation, the step at the label with and without a term for edited copies, a replication on validation images. Writes `out/within_funny.json` and three figures. | dataset |
| `calibration.py` | Ranking against use of the scale: splits squared error into parts, rescales each run's ratings with a cross-validated straight line, compares every two runs with the Holm correction, errors by rating bin, and a frontier run combined with the SigLIP 2 readout. Writes `out/calibration.json` and two figures. | folder only |
| `gpt_runs.py` | The GPT runs: reasoning effort, reasoning tokens, and how closely the API run and the second run of one setting agree. Writes `out/gpt_runs.json`. | folder only |
| `claude_descriptions.py` | No longer used. It reads the joke descriptions of the earlier Opus run, which the run in the report does not have. Not called by `run_all.sh`. Writes `out/retired_old_opus_with_examples/claude_descriptions.json`. | dataset |
| `blur_control.py` | The blur control of the edited-pair test: does a slightly blurred original, with the joke still in it, also get a lower rating? Writes `out/blur_control.json`. | dataset, encoders |
| `ridge_curve.py` | Checks on the ridge readout: how many rated images it needs, how much it moves when the training set is resampled, a finer penalty grid, simple alternatives, the two encoders joined. Writes `out/ridge_curve.json` and three figures. About four minutes. | dataset |
| `layerwise.py` | A ridge readout from each layer of the SigLIP 2 encoder, and the fade-in test with its shuffled-rating control at each layer. Writes `out/layerwise.json`, `out/layerwise_curves.npz`, `out/layerwise_test_predictions.csv`, three figures, and the feature folder. Slow. | dataset, encoders |
| `dataset_checks.py` | Checks cited in Methods: pairs per split, near-duplicate images across splits, token use of the second GPT runs. Writes `out/dataset_checks.json`. | dataset |
| `check_calibration.py`, `check_within_funny.py`, `check_ridge_curve.py`, `check_layerwise.py` | Independent recomputations of the four largest analyses, written separately from the scripts they check. Each prints how many values agree with the saved result file. `check_layerwise.py` also writes `out/check_layerwise.json` and needs the feature folder that `layerwise.py` rebuilds. | dataset (`check_layerwise.py`: also the encoders, unless run with `--skip-encode`) |
| `make_paper_tables.py` | Turns the result files into 13 LaTeX tables (`out/tables/*.tex`). Nine of them are Tables 1-3 and 5-10 of the report; `tab_alpha`, `tab_learning`, `tab_layers` and `tab_misses` hold numbers that Appendices G, L and M give in the text. A few rows are typed in from the HumorDB paper. | folder only |
| `make_paper_figures.py` | Draws the report's figures that are not made by an analysis script (`out/fig_*.pdf` and `.png`). | dataset |
| `run_all.sh` | Runs the analysis scripts above in order, then the tables and the figures. It does not run the check scripts. | dataset, encoders |
| `README.md` | Which rating files are scored, what each script writes, and how the intervals are made. | |
| `out/` | Result files (`*.json`), the tables, and the figures. | |
| `out/retired_old_opus_with_examples/`, `out/tables/retired_old_opus_with_examples/` | No longer used: the result files and tables as they were before Dec 14, made with the earlier Opus run. Kept so its old numbers can be traced. The three figures with dataset photos are left out here too. | |

### `daniel-repo/` (the first pipeline)

Its own `README.md` describes it; the commands there are run from inside `daniel-repo/`.

| File | What it does | Needs |
|---|---|---|
| `src/config.py` | Settings: dataset name, rating column, encoder names, the nine ridge penalties, output folders. | folder only |
| `src/__init__.py`, `scripts/__init__.py` | Empty files that let Python import the two folders. | |
| `README.md`, `requirements.txt`, `.gitignore` | Daniel's instructions for the pipeline, his package list without versions (use the top-level `requirements.txt` instead), and his git settings. | |
| `src/data.py` | Loads one split of HumorDB from Hugging Face. | internet |
| `src/encoders.py` | Loads a pretrained image encoder, freezes it, and turns images into one feature vector each. | internet |
| `src/evaluation.py` | The measures (MAE, RMSE, Pearson, Spearman) and the scatter plot. | folder only |
| `scripts/extract_features.py` | Runs every image through the frozen encoder and saves the features with the ratings (`outputs/features/`). | internet |
| `scripts/train_decoder.py` | Fits the ridge readout on the training features, picks the penalty on the validation images, and saves the model and its ratings. `python -m scripts.train_decoder --encoder siglip2` | folder only |
| `scripts/evaluate.py` | Scores every file of test ratings next to the training-mean baseline. | internet |
| `scripts/zero_shot_llm.py` | Sends each image with one fixed instruction to a model through its API and reads the rating from the reply. This made the four GPT rating files. | API key, internet |
| `run_pipeline.sh` | Runs features, readout and evaluation in order. | internet |
| `outputs/features/` | SigLIP 2 embeddings of every image (768 numbers each) with people's ratings. | |
| `outputs/predictions/` | Per-image ratings: the SigLIP 2 readout, and the four GPT API runs (`openai_<model>_effort-<level>_zeroshot_test.csv`; these copies keep four columns: image index, people's rating, the model's rating, reasoning tokens). | |
| `outputs/models/`, `outputs/metrics/`, `outputs/figures/` | The fitted readout, the penalty search and first scores (Nov 28), and one scatter plot. | |

### `all-models/`

| File | What it does | Needs |
|---|---|---|
| `run_clip.py` | The same recipe with the CLIP ViT-B/32 encoder: features, ridge readout, test ratings, and CLIP's fade-in curves. | dataset, internet |
| `run_gpt_via_codex.py` | The second run of each GPT setting, one image per call through the Codex command-line tool, with the same instruction and image preparation as the API runs. It also prepares the image files (`codex-work/*/images/`, not included). | dataset, Codex account |
| `run_claude_via_cli.py` | The Opus 5.5 run of the report: one image per call through the Claude Code command-line tool, with the GPT instruction word for word, no examples, the tool's default system prompt replaced by an empty one, no tools and no connectors, on the image files prepared for the GPT-6.2 Sol second run (the tool still adds a short preamble of its own; see the top of this README). The rating is the first number in the reply; a reply whose first number is not between 1 and 10 is asked again, up to three tries. A last argument `safe` makes the safe-mode check repeat. | dataset, the prepared image files, Claude account |
| `analyze.py` | The scoring we used for the class presentation (Dec 7): every run scored the same way, with intervals from 5,000 resamples of single images and the GPT rows taken from the second runs. Rerun on Dec 14 with the new Opus run. The report's numbers come from `report-analysis/` instead. Writes `results.json`. | folder only |
| `features/` | CLIP embeddings of every image (512 numbers each). | |
| `predictions/` | Per-image ratings of the CLIP readout, of the three second GPT runs, and of Opus 5.5 (`anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_test.csv`: index, people's rating, Opus's rating; `..._cli_fade.csv`: original, percent faded in, rating; `..._cli_safemode_test.csv`: the safe-mode check repeat). | |
| `codex-work/*/answers.jsonl` | The raw answers of the second GPT runs: image name, rating, tokens used. | |
| `claude-cli-work/*/answers.jsonl` | The raw answers of the Opus 5.5 runs (main run and safe-mode check): image name, rating, the reply, the model that answered, output tokens. The main run kept the first 200 characters of each reply, the check run 2,000. | |
| `fade_clip.npz`, `fade_*_codex.csv`, `clip_check.json`, `results.json` | CLIP's fade-in curves; the GPT ratings of six faded pairs; the CLIP rerun set beside the first pipeline's numbers; the Dec 7 scores. | |

### `claude-ratings/`

Everything here belongs to the earlier Opus run with 24 rated examples and is **no longer used in the report**. It is kept as a record. One file is still read by another script: `all-models/run_gpt_via_codex.py` takes the six faded pairs from `claude_fade_in.csv`.

| File | What it does | Needs |
|---|---|---|
| `README.md` | What that run did (written for the Dec 7 talk), with a note that it is no longer used. | |
| `claude_test_ratings.csv` | For each of the 706 test images: Claude's rating, its yes or no, and its short description. | |
| `anthropic_claude-opus-5-5_24-examples_test.csv` | The same ratings in the format of the other rating files. | |
| `claude_practice_ratings.csv` | The practice round on 240 validation images: four ways of asking (two Claude models, each with and without rated examples). | |
| `claude_fade_in.csv` | Claude's ratings and descriptions of six faded pairs. | |
| `score_claude.py` | Scores Claude's test ratings (Dec 7 version; the report uses `report-analysis/`). Writes `results_claude.json`. | folder only |
| `make_fade_picture.py` | Draws one faded pair above Claude's ratings of it. | dataset |

### `pairs/`

| File | What it does | Needs |
|---|---|---|
| `make_pair_index.py` | Builds `test_rows.csv` (the 706 test images) and `test_pairs.csv` (the 301 pairs), and checks file names, ratings and labels against the dataset authors' own files. Python 3.11 or newer. | dataset |
| `sources/` | Three files from the dataset authors' public repository (`github.com/kreimanlab/HumorDB`): the map from edited copies to originals (`mod2org.csv`), their mean ratings (`range_ratings_mean.txt`), and their test list (`test_data.json`). | |
| `README.md` | Where each source file comes from and what was checked. | |

### `artem-tests/`

| File | What it does | Needs |
|---|---|---|
| `split_test.py` | First version of funny or not and how funny, and of the readout fitted without edited images, on SigLIP 2. Writes `results_split.json`. | dataset |
| `fade_in_test.py` | First version of the fade-in test with its shuffled-rating control, on SigLIP 2. Writes `results_fade_in.json` and `fade_in_curves.npz`. | dataset, encoders |

### Top level and `results/` (interim report, Nov 28)

| File | What it does | Needs |
|---|---|---|
| `run_local.py` | Runs the three steps of `daniel-repo/` with local copies of the data and the SigLIP 2 weights instead of downloads; used on Nov 28 to run the first pipeline on a laptop. `python run_local.py <folder with the SigLIP 2 weights>`; it also expects the test file at `data/test.parquet`. | dataset, encoders |
| `paired_analysis.py` | The first pair analysis: the readout's change in rating between an original and its edited copy, set beside people's. Writes the files in `results/`. | folder only |
| `pair_example.py` | Draws one example pair with people's and the readout's ratings. | dataset |
| `check_scores.py` | Recomputes the error of the SigLIP 2 readout and of the training-mean baseline, with an interval over scenes. | dataset |
| `run_first_pipeline_locally.sh` | The runner used on Nov 28. It expects our original environment and does not run here. | |
| `results/` | What that first analysis wrote: the scores, the change for each pair, one chart, and the list of packages installed on Nov 28 (`environment.txt`). | |
| `requirements.txt` | The packages and versions we used. | |

## Which result file feeds which part of the report

Section numbers are those of the report's main text. Appendix letters are those of the final report (Dec 14, 2026); the appendix title is given too.

| Result file in `report-analysis/out/` | Used for |
|---|---|
| `dataset_checks.json` | Section 3.1 (Dataset); Appendices A (The dataset in numbers) and D.1 |
| `paper_numbers.json`, `yardsticks.json` | Section 3.2 (Evaluation: training-mean baseline, comparison score); Section 4.1 (the main results table and the scatter plots); Appendix E.1 |
| `calibration.json` | Section 4.2 (rescaled RMSE, error decomposition); Appendices D.5, E.2, H (Error decomposition) and I (Pairwise run comparisons) |
| `gpt_runs.json` | Section 4.2 (reasoning effort, second runs); Appendix F (Reasoning effort and GPT repeats) |
| `label_separation.json`, `within_funny.json`, `straight_line_rater.json` | Section 4.3 (funny or not, and how funny); Appendices D.6, E.3 and J (Test 1: AUC and range/noise controls) |
| `blur_control.json`, and `artem-tests/results_split.json` | Section 4.4 (removing the joke) and its controls; Appendices D.7, E.4 and K (Pair and blur controls) |
| `layerwise.json`, and `artem-tests/results_fade_in.json` | The fade-in test (mentioned in Section 3.5; described in D.8); Appendices D.8, E.5 and L (Fade-in example and layer analysis). The Opus 5.5 curve in the fade-in example comes from `all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_fade.csv`. |
| `ridge_curve.json` | Section 4.1 (the learning-curve figure); Appendices E.6 (Readout robustness) and G (Ridge penalty and training size). The penalty search of Section 3.3 itself is in `daniel-repo/outputs/metrics/siglip2_ridge_alpha_search.csv` (SigLIP 2) and `all-models/run_clip.py` (CLIP). |
| `paper_numbers.json` (`opus_largest_misses`), `tables/tab_misses.tex` | Appendix M (Opus 5.5 error examples; the numbers are in its text). Five images tie at the fifth-largest overestimate (4.5 points); Appendix M counts all five, while these two files list only one of them. |

How each frontier model was asked (Section 3.4, Appendices B and D.4): `daniel-repo/scripts/zero_shot_llm.py` (GPT API runs), `all-models/run_gpt_via_codex.py` (GPT second runs) and `all-models/run_claude_via_cli.py` (Opus 5.5). All three send the same instruction with one image and no examples.

Nothing in the report uses `claude_descriptions.py`, `tab_descriptions`, `tab_practice` or the validation-fitted line for Opus 5.5 any more; they belonged to the earlier Opus run.

## How we know it works

- Each of the four largest analyses has a check script written separately from it. Rerun on Dec 14, 2026 (after the new Opus run was put in) from a copy of this folder with the dataset files in place, they agreed with the saved result files on 874 of 874 values (`check_within_funny.py`), 818 of 818 (`check_calibration.py`; fewer than on Dec 13 because the checks of the earlier Opus run's practice round and validation line were removed with it) and 1,729 of 1,737 (`check_ridge_curve.py`). The eight that differ belong to one side analysis (nearest neighbours in place of ridge) and differ by 0.0003 at most; the same eight differed on Dec 13. The layer analysis does not use any frontier model, so it did not change: `out/layerwise.json` is the Dec 10 file, and the saved `out/check_layerwise.json` is from the full run of its check on Dec 12, which also encodes a sample of images again; it holds 660 of 660. (`check_layerwise.py` needs the feature folder that `layerwise.py` rebuilds, which is not included.)
- On Dec 14, 2026, in the same copy, `sh report-analysis/run_all.sh` rewrote its result files, the 13 tables and the figures. Every result file, table and `.png` came out identical to the saved file, byte for byte; the `.pdf` files differed only in their creation date.
- The commands of step 1 were run in a fresh extraction of this zip with no dataset files; all ran, and the files they rewrote came out identical to the saved ones (`results/matched_image_changes.pdf` differed only in its creation date).
- `pairs/make_pair_index.py` checks the test file's SHA-256 and every file name, rating and label against the dataset authors' files.

## Who wrote the code

The report's AI use section says how each part was written. In short: `daniel-repo/` is the first pipeline from Daniel's repository, and most of the code in the other folders was written with AI assistance.

## Credit

HumorDB: Jain, Kreiman and dos Santos Alves Feitosa, "HumorDB: Can AI understand graphical humor?", ICCV 2025. Dataset: `huggingface.co/datasets/kreimanlab/HumorDB`. Code and source files: `github.com/kreimanlab/HumorDB`.
