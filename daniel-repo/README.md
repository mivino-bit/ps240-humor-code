# ps240-project

Final project for PHYSICS 240 — Daniel Rosario and Vincent Honrubia.

**Question:** Can frozen pretrained image representations predict how funny people find an image?

We encode each [HumorDB](https://huggingface.co/datasets/kreimanlab/HumorDB) image with a frozen
[SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224) encoder (768 numbers per image),
fit a ridge-regression decoder to the average human funniness rating (`range_ratings_mean`, 1–10 scale),
and compare against a baseline that always predicts the training-set mean. Extensions swap in CLIP
ViT-B/32 and compare with a zero-shot frontier multimodal model.

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset (~330 MB) and model weights download automatically from Hugging Face on first run.

## Running the experiment

All commands are run from this folder with the virtual environment active.

```bash
./run_pipeline.sh          # SigLIP 2 only
./run_pipeline.sh clip     # SigLIP 2 + CLIP comparison
```

Or step by step:

| Step | Command | What it does |
|---|---|---|
| 1–3 | `python -m scripts.extract_features --encoder siglip2` | Image → processor → frozen encoder → feature vector, for train/validation/test |
| 4 | `python -m scripts.train_decoder --encoder siglip2` | Fits ridge on train, picks alpha by validation RMSE, predicts validation and test |
| 5 | `python -m scripts.evaluate` | MAE, RMSE, and correlations on test vs. the training-mean baseline; scatter plots |

Use `--encoder clip` in steps 1–4 for the CLIP comparison.

### Zero-shot frontier model (extension)

Install the provider's SDK (`pip install openai`, `anthropic`, or `google-genai`), set its API key
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`), then:

```bash
# Pilot on 20 test images first to check cost and answer parsing
python -m scripts.zero_shot_llm --provider openai --model <model-name> --limit 20
# Full test set (resumes automatically if interrupted)
python -m scripts.zero_shot_llm --provider openai --model <model-name>
python -m scripts.evaluate
```

If the model skips some images, `evaluate` also scores the baseline on exactly those images.

## Layout

```
src/
  config.py         dataset name, encoder checkpoints, ridge alpha grid, output paths
  data.py           loads a HumorDB split (image + range_ratings_mean only)
  encoders.py       frozen encoder + matching image processor -> feature vectors
  evaluation.py     MAE / RMSE / correlation and the predicted-vs-human plot
scripts/
  extract_features.py
  train_decoder.py
  evaluate.py
  zero_shot_llm.py
outputs/
  features/         <encoder>_<split>.npz  (X = features, y = ratings)       [git-ignored]
  models/           <encoder>_ridge.joblib  (scaler + ridge pipeline)          [git-ignored]
  predictions/      <method>_<split>.csv    (index, human_rating, predicted_rating)
  metrics/          test_metrics.csv, <encoder>_ridge_alpha_search.csv
  figures/          <method>_test_scatter.png
```

## Method notes

- The dataset's own train / validation / test splits are kept as-is (edited image pairs stay within one split).
- Encoder weights are frozen; features come from the model's `get_image_features` (the pooled image embedding).
- The decoder is `StandardScaler` + `Ridge` from scikit-learn: predicted rating = w·x + b over the 768 features.
  Standardizing first means the ridge penalty treats every feature dimension equally.
  Alpha is chosen from `RIDGE_ALPHAS` in `src/config.py` by lowest validation RMSE; the decoder is fit on training data only.
- The test split is only used for final evaluation.

## References

- Jain, Feitosa & Kreiman (2025). *HumorDB: Can AI understand graphical humor?*
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision.*
- Tschannen et al. (2025). *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features.*
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
