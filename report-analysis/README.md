# Analyses for the final report

The report's numbers, tables of numbers and figures come from the scripts in this folder (a few table rows are typed in from the HumorDB paper). The scripts read the per-image ratings and features made earlier and write to `out/`. The README one level up says how to set up, which scripts need the dataset files or the encoders, and how to run everything.

## Which ratings are scored

| Run | File | Made by |
|---|---|---|
| CLIP + ridge | `all-models/predictions/clip_ridge_test.csv` | `all-models/run_clip.py` |
| SigLIP 2 + ridge | `daniel-repo/outputs/predictions/siglip2_ridge_test.csv` | the main pipeline in `daniel-repo/` |
| GPT-6.1 Terra, effort none and medium; GPT-6.2 Sol, effort medium and high | `daniel-repo/outputs/predictions/openai_*_zeroshot_test.csv` | OpenAI API runs (`daniel-repo/scripts/zero_shot_llm.py`); the copies here keep four of its columns |
| The same three GPT settings, second run | `all-models/predictions/*_codex*.csv` | `all-models/run_gpt_via_codex.py` |
| Opus 5.5 (Claude Opus 5.5, effort medium) | `all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_test.csv` | `all-models/run_claude_via_cli.py`: the GPT instruction word for word, one image per call, no examples, the same prepared image files as the GPT second runs |

The API runs are the main GPT runs. The Codex runs are kept as a second run of the same setting.

All three frontier models are asked the same way. The Opus 5.5 fade-in ratings are in `all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_fade.csv`.

**No longer used (Dec 14, 2026):** the earlier Opus 5.5 run in `claude-ratings/` (24 rated examples first, a joke description and a yes or no with each rating, chosen on a practice round of 240 validation images). It was replaced so that every frontier model is asked the same way. Its files are kept, not deleted. What the analyses dropped with it: Opus's joke descriptions and yes or no answers (`claude_descriptions.py`, `tab_descriptions`), the practice round (`tab_practice`, the practice parts of `paper_numbers.py` and `calibration.py`), and the line fitted on validation images for Opus (`calibration.py`, part 3(c)). The last outputs made with the old run are in `out/retired_old_opus_with_examples/` (the old versions of `tab_descriptions`, `tab_practice` and `tab_misses` are also in `out/tables/retired_old_opus_with_examples/`).

## What each file does

| File | What it does | Writes |
|---|---|---|
| `common.py` | Shared loading code: people's ratings for the 706 test images, the funny label, edit status, the pairs, the scenes, and every run's ratings, all in the same order. Also the scene resampling used for every interval. | nothing |
| `paper_numbers.py` | The main scores of every run: error measures, spread, funny or not by the top-half rule, correlation among funny images, and the edited-pair scores, with 95% intervals. Also the dataset counts and the images on which Opus 5.5 was furthest from people. | `out/paper_numbers.json` |
| `yardsticks.py` | Two predictors that never look at the image (edited copy or not; funny label only), people's second measure (the comparison votes), correlations inside edit groups, and each run's pair drop in units of its own spread. | `out/yardsticks.json` |
| `label_separation.py` | How well each set of ratings separates funny from not-funny images (area under the ROC curve), over all test images and over unedited images only, with people's own rating scored the same way. | `out/label_separation.json` |
| `straight_line_rater.py` | A simulation: how low would the correlation among funny images be for a rater that follows funniness along one straight line? | `out/straight_line_rater.json` |
| `within_funny.py` | The same question in more depth: the range-restriction formula, a noise simulation, and a replication on validation images. | `out/within_funny.json`, `out/within_funny*.pdf` and `.png` |
| `calibration.py` | Ranking against use of the scale: splits squared error into parts, rescales each run's ratings with a straight line, compares every two runs with a correction for many comparisons, and combines a frontier run with the SigLIP 2 readout. | `out/calibration.json`, `out/calibration_*.pdf` |
| `gpt_runs.py` | The GPT runs: reasoning effort, reasoning tokens, and how closely two runs of the same setting agree. | `out/gpt_runs.json` |
| `claude_descriptions.py` | No longer used: reads the earlier Opus run's joke descriptions. Not called by `run_all.sh`. | `out/retired_old_opus_with_examples/claude_descriptions.json` |
| `blur_control.py` | The blur control for the edited-pair test: does a slightly blurred original, with the joke still in it, also get a lower rating? | `out/blur_control.json` |
| `ridge_curve.py` | Checks on the ridge readout: how much rated data it needs, how much it moves when the training set is resampled, a finer penalty grid, simple alternatives, and the two encoders joined. | `out/ridge_curve.json`, `out/ridge_curve_*.pdf` |
| `layerwise.py` | A ridge readout from each layer of the SigLIP 2 image encoder, and the fade-in test at each layer with its shuffled-rating control. | `out/layerwise.json`, `out/layerwise_curves.npz`, `out/layerwise_test_predictions.csv`, `out/layerwise_*.pdf` and `.png`, and the feature folder `out/layerwise_features/` (not included here) |
| `dataset_checks.py` | Checks cited in the Methods section: pairs per split and whether any pair crosses splits; near-duplicate images across splits; token use of the Codex reruns. | `out/dataset_checks.json` |
| `check_*.py` | Independent re-computations of `within_funny`, `calibration`, `ridge_curve` and `layerwise`, written separately from the scripts they check. Run each after the script it checks. | printed comparison (`check_layerwise.py` also writes `out/check_layerwise.json`) |
| `make_paper_tables.py` | Turns the JSON files into the report's LaTeX tables. | `out/tables/*.tex` |
| `make_paper_figures.py` | Draws the data figure, the methods diagram, the scatter plots, the funny-or-not figure, the edited-pair figure and the fade-in example. | `out/fig_*.pdf` and `.png` (the three that show dataset photos are not included here) |

## Running them

From the top of the folder, after the setup in the README one level up:

    sh report-analysis/run_all.sh

or one at a time, for example

    python report-analysis/paper_numbers.py

The docstrings give the command as `humor-interim/.venv/bin/python humor-interim/report-analysis/<name>.py`, which was our working layout. Most scripts take from a few seconds to about half a minute on a laptop. `ridge_curve.py` takes about four minutes. `layerwise.py` is the slow one: it runs the encoder on every image and every faded image.

## How intervals are made

An original image and its edited copy are nearly the same picture, so they are treated as one unit, a scene. The test set has 405 scenes. Each interval comes from drawing 405 scenes at random with repeats, 10,000 times, recomputing the number each time, and taking the middle 95% of the results. For numbers about pairs, the 301 pairs are drawn instead. Three analyses use 5,000 draws: the blur control (209 pairs), and the classifier and the readout fitted without edited images in `artem-tests/split_test.py`.
