# HumorDB test-image pairing

`test_rows.csv` is keyed by zero-based `index` in the official Hugging Face test split. The filenames come from the parquet `image.path` column before PIL decoding. `test_pairs.csv` contains one row for each published original/edited mapping whose two endpoints are present in that split. Both indices refer to `test_rows.csv`. For either human or model ratings, use original minus edited. A negative difference means the edited version was rated funnier.

`make_pair_index.py` regenerates both tables with Python 3.11+ and PyArrow. It verifies the parquet SHA-256, uniqueness of filenames, agreement of all 706 filenames and ratings with the independent author records, and absence of repeated images across the matched pairs. Run `python pairs/make_pair_index.py` from the top of the folder with the source files in `sources/`; the test parquet is not included and has to be downloaded first (see the README one level up).

| Source | Use |
| --- | --- |
| [Hugging Face test parquet, revision d08336c](https://huggingface.co/datasets/kreimanlab/HumorDB/blob/d08336cca09d37f95afe7a9ae2ee1f65fba45f2b/data/test-00000-of-00001.parquet) | Test index, filename, binary label, and mean human funniness. SHA-256 `a82e452a560a0fdd7983baeb6e06b07a0028df8388d65f78862fa2ce9e47d45e`. |
| [Original/modified pair map](https://github.com/kreimanlab/HumorDB/blob/d08268a0393e89b1bf82a3d15eb44e4fad75bfcb/mod2org.csv) | Column 1 is the edited image; column 2 is its original. |
| [Author test manifest](https://github.com/kreimanlab/HumorDB/blob/d08268a0393e89b1bf82a3d15eb44e4fad75bfcb/LlaVA_files/test_data.json) | Cross-check test membership and binary label against each image’s folder. The manifest order is independent of the HF indices. |
| [Authors’ published range ratings](https://github.com/kreimanlab/HumorDB/blob/d08268a0393e89b1bf82a3d15eb44e4fad75bfcb/range_ratings_mean.txt) | Cross-check every continuous target by filename to absolute tolerance 1e-9. |

## Reconstructed pair set

The public pairing file links 301 disjoint pairs (602 unique images) among the 706 test images. Exactly 300 pairs have one `Funny` and one `Not_Funny` binary label. `O1259.jpg` and `M657.jpg` are both labeled `Not_Funny`, although their average 1–10 ratings differ (5.40 and 1.33). Our analyses use all 301 verified pairs; the column `opposite_binary` marks the 300 pairs whose two images carry opposite labels. [Table 1 in the paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Jain_HumorDB_Can_AI_understand_graphical_humor_ICCV_2025_paper.pdf#page=5) reports 300 pairs and 300 images of each binary label. The 300 pairs with opposite labels match these counts. Whether they are the same set as the authors’ `testOnlyPairs` list was not checked.

The continuous target gives 257 original wins, 43 edit wins and one tie in the full paired set (tie tolerance 1e-12). Always guessing the original would match the human ordering for 257/300 (85.7%) of the non-tied pairs. So agreement on the direction of a change has to be read against 85.7%, not 50%.
