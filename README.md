# iJAFFE = JAFFE — note, reproduction code, and the LIMEFLDL/PULIME comparison

Companion repository for the note **“iJAFFE = JAFFE: A Note on Dataset Rebranding and Naming Ambiguity, and Misattribution”**, which documents two problems in Jia et al. (2025, ICML):

1. **Dataset naming.** `JAFFE` / `iJAFFE` and `Emotion6` / `iEmo` are tabular and image representations of *the same two datasets*, not four datasets.
2. **A transcription error in Table 2**, where the LIMEFLDL row for JAFFE images (index 7) was copied into the Emotion6 images row (index 8) under the RBF-LDL-LRR black-box model.

| | |
| --- | --- |
| Note (Markdown) | [`note/ijaffe_note.md`](note/ijaffe_note.md) |
| Note (PDF) | [`note/ijaffe_note.pdf`](note/ijaffe_note.pdf) |
| LaTeX source | [`note/ijaffe_note.tex`](note/ijaffe_note.tex) |

## Repository layout

```
note/                         the note itself (Markdown, PDF, LaTeX)
code/
├── requirements.txt
├── verify_data.py            checks the dataset layout before you run anything
├── GLIME/                    LIMEFLDL (GLIME-based) pipeline
│   ├── LRR_1_SJ.py           JAFFE images    (dataset tag "SJ")
│   ├── LRR_1_E6.py           Emotion6 images (dataset tag "E6")
│   ├── lime_image.py, lime_base.py, wrappers/, utils/, MultiOutput/
│   ├── jaffed_test/          213 JAFFE TIFFs + newread.xlsx
│   ├── emotion_6/            emotion6.mat + all 1980 Emotion6 JPEGs
│   ├── results/              recorded LIMEFLDL logs for Emotion6
│   └── test_result/mse/      output directory for new runs
├── test_jar/                 Jaccard consistency (LIMEFLDL side)
│   ├── e6_lrr_1.py, sj_lrr_1.py
│   └── results/              lrr_1_e6 / lrr_1_sj consistency logs
├── test_lime/                PULIME baseline (stock LIME)
│   ├── lrr_1_e6.py
│   └── results/              recorded PULIME logs for Emotion6
└── LDL_algorithm/            label distribution learning models and metrics
```

## 1. Environment

The runs reported in the note used the conda environment pinned in `code/requirements.txt` (Python 3.7.16, `torch 1.13.1`, `scikit-learn 1.0.2`, `scikit-image 0.19.3`). Use Python 3.7–3.9 for those exact pins:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r code/requirements.txt
```

A modern stack also works, and is what the smoke tests below were run on: Python 3.12.9, `torch 2.6.0+cpu`, `scikit-learn 1.5.2`, `scikit-image 0.26.0`, `numpy 2.5.5`. Two constraints apply there:

- `scikit-learn < 1.6` — from 1.6 on, `Pipeline.predict` calls `get_tags()` and the `LDL_*` estimators do not implement `__sklearn_tags__`.
- `skimage.future.graph` no longer exists; `code/GLIME/utils/generic_utils.py` has a two-line `try/except` that falls back to `skimage.graph.RAG` (same class, no numerical change). This is the only edit made to upstream code besides path normalisation.

## 2. Data

Both image sets are included, so nothing has to be downloaded.

**JAFFE images** — 213 TIFFs in `code/GLIME/jaffed_test/jaffedbase/`, labelled by `newread.xlsx` (columns `HAP, SAD, SUR, ANG, DIS, FEA`; the script takes `iloc[:, 1:-2]`).

**Emotion6 images** — all 1980 JPEGs in `code/GLIME/emotion_6/combined_images/` (`1.jpg` … `1980.jpg`), together with the label matrix `emotion6.mat` (key `labels`). Provenance and re-use caveats are in [`code/GLIME/emotion_6/README.md`](code/GLIME/emotion_6/README.md).

The label matrix is **1980 × 7**: Ekman's six emotions **plus neutral**. JAFFE, by contrast, is 6-dimensional (neutral is an image category there, not a graded dimension) — see the note. The two pipelines therefore do not share a label space.

```bash
cd code && python verify_data.py     # 213 images, 1980 images, 1980x7 labels, rows sum to 1
```

> All scripts pair images with labels through `os.listdir` order, without sorting. Do not rename, add, or delete files inside `jaffedbase/` or `combined_images/`.

## 3. Run

`LDL_algorithm` and the `GLIME.*` package imports need the `code/` directory on `PYTHONPATH`.

**LIMEFLDL — faithfulness (Emotion6 images, the corrected row of Table 2)**

```bash
cd code/GLIME
PYTHONPATH=.. python LRR_1_E6.py
```

**LIMEFLDL — faithfulness (JAFFE images)**

```bash
cd code/GLIME
PYTHONPATH=.. python LRR_1_SJ.py
```

**Jaccard consistency (both image datasets)**

```bash
cd code/test_jar
PYTHONPATH=.. python e6_lrr_1.py      # writes results/LRR_1_E6_consistency_jaccard.txt
PYTHONPATH=.. python sj_lrr_1.py      # writes results/LRR_1_sj_consistency_jaccard.txt
```

**PULIME baseline (Emotion6 images)** — needs `pip install lime==0.2.0.1`

```bash
cd code/test_lime
PYTHONPATH=.. python lrr_1_e6.py      # writes results/lrr_1_e6_faithfulness_*.txt
```

Windows PowerShell: replace `PYTHONPATH=.. python X.py` with `$env:PYTHONPATH=".."; python X.py`.

Cost: 10 repetitions over the test split, 100 weighted-regression fits per image (LBFGS, 500 iterations). One explanation takes ≈1.7 s with `num_samples=8`, i.e. ≈20 s at the configured `num_samples=100`:

| | test images | per repetition | 10 repetitions |
| --- | --- | --- | --- |
| JAFFE | 64 | ≈20 min | ≈3–4 h |
| Emotion6 | 594 | ≈3.5 h | ≈30–35 h |

## 4. What the pipeline does

| Step | JAFFE (`LRR_1_SJ.py`) | Emotion6 (`LRR_1_E6.py`) |
| --- | --- | --- |
| Input | 213 TIFF, resized to 256 × 256 RGB | 1980 JPEG, resized to 256 × 256 RGB |
| Preprocess | `rgb2gray`, then ravel per image | ravel per image |
| Scaling | L2 `Normalizer` | L2 `Normalizer` |
| Projection | `PCA(149)` | `PCA(168)` |
| Labels | 6 ratings from `newread.xlsx` | 7 columns of `emotion6.mat` |
| Black box | `LDL_LRR_1(max_iterations=500)` — RBF kernel | `LDL_LRR(max_iterations=500)` — no RBF kernel |
| Split | 70 / 30, `random_state=2024` | 70 / 30, `random_state=2024` |
| Explainer | GLIME `LimeImageExplainer(kernel_width=0.25, random_state=2024)` | same |
| Segmentation | quickshift `kernel_size=4, max_dist=200, ratio=0.2` | same |
| Sampling | `num_features=10`, `num_samples=100` | same |

## 5. LIMEFLDL vs PULIME on Emotion6 images

Recorded logs, 10 repetitions, `mean ± std` (`code/GLIME/results/` and `code/test_lime/results/`):

| Metric | LIMEFLDL | PULIME | Better |
| --- | --- | --- | --- |
| Chebyshev ↓ | 0.00853 ± 0.00010 | 0.00019 ± 0.00002 | PULIME |
| Clark ↓ | 0.05161 ± 0.00079 | 0.00320 ± 0.00037 | PULIME |
| Canberra ↓ | 0.10621 ± 0.00108 | 0.00592 ± 0.00048 | PULIME |
| KL ↓ | 0.00065 ± 0.00002 | −0.000003 ± 0.000012 | PULIME |
| Cosine ↑ | 0.99951 ± 0.00001 | 0.9999993 ± 0.0000001 | PULIME |
| Intersection ↑ | 0.98756 ± 0.00011 | 0.99980 ± 0.00002 | PULIME |
| Jaccard ↑ | 0.2050 ± 0.0583 | 0.2150 ± 0.1040 | no clear difference |

The Jaccard row comes from `test_jar/results/lrr_1_e6_consistency_jaccard.txt` and `test_lime/results/lrr_1_e6_consistency_jaccard.txt`; the two standard deviations overlap, so nothing should be claimed from it.

For JAFFE images the recorded Jaccard values are LIMEFLDL `0.7903 ± 0.1055` and PULIME `0.7470 ± 0.1220` (both logs are included).

## 6. Known limitations

Stated up front rather than buried, because a reproduction package that oversells itself is worse than no package.

1. **The two sides of the comparison may not share a black box.** The note names the model **RBF-LDL-LRR**. `LRR_1_SJ.py`, `test_jar/e6_lrr_1.py` and the PULIME baseline all instantiate `lrr.py::LDL_LRR_1`, which applies an RBF kernel. `LRR_1_E6.py` instead instantiates `_ldl_lrr.py::LDL_LRR`, which has **no** RBF kernel — and still imports `LDL_LRR_1` without using it, which looks like an accidental swap. As shipped, the LIMEFLDL numbers for Emotion6 cannot be reproduced against the model the note names.
2. **`PCA(243)` for JAFFE is arithmetically impossible.** 243 is the dimensionality of the *tabular* JAFFE features from the LDL repository; 149 is the number of training images (`0.7 × 213`). PCA cannot return more components than `min(n_samples, n_features)`, and there are only 213 images in total, so no PCA on this data can produce 243 dimensions. The code uses 149, which is exactly the number of training samples.
3. **Label spaces differ in size** (6 for JAFFE, 7 for Emotion6). KL, Intersection and Jaccard are all computed on vectors of matching width within a dataset, but the two datasets are not directly comparable.
4. **The PULIME logs contain several appended runs.** Each `.txt` holds more than one session; the values tabulated above come from the last complete ten-round block. `grep "±"` and take the last match.
5. **Jaccard is a consistency metric, not a faithfulness metric.** It measures overlap of the top-6 features across repetitions; higher is more stable. It is not comparable in direction with Chebyshev or Canberra.

## 7. Verification status

Smoke-tested on 2026-12-08 with the modern stack in §1: JAFFE pipeline loads 213 images, fits, predicts, explains one test image and scores it; Emotion6 pipeline loads, fits and predicts on a 360-image subset; `verify_data.py` passes on the shipped data (213 / 1980 / 1980×7). The full 10-repetition runs were not repeated here.

## 8. Attribution

- `code/GLIME/` derives from **GLIME: General, Stable and Local LIME Explanation** (NeurIPS 2023, spotlight), itself adapted from [LIME](https://github.com/marcotcr/lime), redistributed here in modified form for reproduction only.
- `code/test_lime/` runs the public `lime==0.2.0.1` package as the PULIME baseline.
- `code/LDL_algorithm/` is the label distribution learning toolbox used by the original project.
- The note itself (`note/`) is original work.

If you reuse this repository, cite the original GLIME and LIME papers alongside the note.
