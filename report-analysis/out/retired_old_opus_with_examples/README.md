# Outputs made with the earlier Opus 5.5 run (no longer used)

These are copies of `report-analysis/out/` as it stood before Dec 14, 2026, when every analysis still read the earlier Opus 5.5 run in `claude-ratings/` (24 rated examples first; a joke description, a yes or no and a rating for each image).

On Dec 14 Opus 5.5 was rerun exactly like the GPT models, and every script now reads that run (`all-models/predictions/anthropic_claude-opus-5-5_effort-medium_zeroshot_cli_test.csv` and `..._fade.csv`). The files here are kept so the old numbers can be traced. Nothing in the report uses them.

- `*.json`, `*.pdf`, `tables/`: the outputs and tables as they were.
- `claude_descriptions.json` (and an identical copy, `claude_descriptions_from_out.json`): the joke-description analysis. It needs the old run's descriptions, so it has no counterpart for the new run.
- `../tables/retired_old_opus_with_examples/`: `tab_descriptions.tex` and `tab_practice.tex`, which are no longer made, and the old `tab_misses.tex` with Opus's descriptions.
