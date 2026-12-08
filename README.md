# iJAFFE = JAFFE — note and reproduction code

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
note/                     the note itself (Markdown, PDF, LaTeX)
code/
├── requirements.txt
├── GLIME/                image explanation pipeline
│   ├── LRR_1_SJ.py       JAFFE images    (dataset tag "SJ")
│   ├── LRR_1_E6.py       Emotion6 images (dataset tag "E6")
│   ├── lime_image.py     GLIME image explainer
│   ├── lime_base.py      weighted local regression
│   ├── wrappers/         quickshift segmentation wrapper
│   ├── utils/            sampling and faithfulness utilities
│   ├── MultiOutput/      ridge regressor used by lime_base
│   ├── jaffed_test/      JAFFE images + ratings  (included, 15 MB)
│   ├── emotion_6/        Emotion6 rating matrix (images NOT included)
│   └── test_result/mse/  output directory
└── LDL_algorithm/        label distribution learning models and metrics
```

Only the image-dataset pipelines are included. The tabular-dataset experiments and the remaining exploratory scripts of the original project are omitted.

## 1. Environment

The runs reported in the note were produced with the conda environment pinned in `code/requirements.txt` (Python 3.7.16, `torch 1.13.1`, `scikit-learn 1.0.2`, `scikit-image 0.19.3`). Use Python 3.7–3.9 if you want those exact versions:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r code/requirements.txt
```

A modern stack also works, and is what the smoke test below was run on: Python 3.12.9, `torch 2.6.0+cpu`, `scikit-learn 1.5.2`, `scikit-image 0.26.0`, `numpy 2.5.5`. Two constraints apply there:

- `scikit-learn < 1.6` — from 1.6 on, `Pipeline.predict` calls `get_tags()` and the `LDL_*` estimators do not implement `__sklearn_tags__`.
- `skimage.future.graph` no longer exists; `code/GLIME/utils/generic_utils.py` contains a two-line `try/except` that falls back to `skimage.graph.RAG` (same class, no numerical change). This is the only edit made to the upstream code.

## 2. Data

**JAFFE images — included.** 213 TIFF files in `code/GLIME/jaffed_test/jaffedbase/`, labelled by `code/GLIME/jaffed_test/newread.xlsx`: columns `HAP, SAD, SUR, ANG, DIS, FEA` (six ratings, `iloc[:, 1:-2]`). Source: Lyons et al., *The Japanese Female Facial Expression (JAFFE) Database*.

**Emotion6 images — not included.** The release is 1980 JPEGs (~190 MB), which does not belong in a git history. Obtain the images from the original Emotion6 release and place them as:

```
code/GLIME/emotion_6/combined_images/1.jpg … 1980.jpg
```

The label matrix `code/GLIME/emotion_6/emotion6.mat` (key `labels`) **is** included, because it is the preprocessed supervision actually used by the script. Note that it is **1980 × 7**, not 1980 × 6: the Emotion6 pipeline optimizes a seven-way distribution, while the JAFFE pipeline optimizes six. The two pipelines therefore do not share a label space.

> The scripts read images with `os.listdir` and pair them with the label matrix by position, without sorting. Do not rename, add, or delete files inside `combined_images/`; the listing order must stay identical to the order in which the label matrix was built.

## 3. Run

Both scripts resolve their data paths relative to the working directory, so run them from `code/GLIME`. `LDL_algorithm` and the `GLIME.*` package imports need the parent directory on `PYTHONPATH`.

```bash
cd code/GLIME
PYTHONPATH=.. python LRR_1_SJ.py      # JAFFE images
PYTHONPATH=.. python LRR_1_E6.py      # Emotion6 images
```

Windows PowerShell:

```powershell
cd code\GLIME
$env:PYTHONPATH = ".."
python LRR_1_SJ.py
python LRR_1_E6.py
```

Both scripts run **10 repetitions** over the test split, and every image needs 100 weighted-regression fits (LBFGS, 500 iterations each). Measured on CPU, one explanation takes ≈1.7 s with `num_samples=8`, which extrapolates to ≈20 s at `num_samples=100`:

| | test images | per repetition | 10 repetitions |
| --- | --- | --- | --- |
| JAFFE | 64 | ≈20 min | ≈3–4 h |
| Emotion6 | 594 | ≈3.5 h | ≈30–35 h |

## 4. What the pipeline does

| Step | JAFFE images (`LRR_1_SJ.py`) | Emotion6 images (`LRR_1_E6.py`) |
| --- | --- | --- |
| Input | 213 TIFF, resized to 256 × 256 RGB | 1980 JPEG, resized to 256 × 256 RGB |
| Preprocess | `rgb2gray`, then ravel per image | ravel per image |
| Scaling | L2 `Normalizer` | L2 `Normalizer` |
| Projection | `PCA(149)` | `PCA(168)` |
| Labels | 6 ratings from `newread.xlsx` | 7 columns of `emotion6.mat` |
| Black box | `LDL_LRR_1(max_iterations=500)` | `LDL_LRR(max_iterations=500)` |
| Split | 70 / 30, `random_state=2024` | 70 / 30, `random_state=2024` |
| Explainer | GLIME `LimeImageExplainer(kernel_width=0.25, random_state=2024)` | same |
| Segmentation | quickshift `kernel_size=4, max_dist=200, ratio=0.2` | same |
| Sampling | `num_features=10`, `num_samples=100` | same |

## 5. Outputs

- Local predictions per repetition: `code/GLIME/{SJ,E6}_Q1_{1..10}_LRR_1.npy`
- Faithfulness metrics appended to `code/GLIME/test_result/mse/LRR_1_{SJ,E6}_faithfulness_{metric}.txt`
- Metrics computed: Chebyshev, Clark, Canberra, KL, Cosine, Intersection, each as `mean ± std` over the 10 repetitions.

## 6. Known limitations

Stated up front rather than buried, because a reproduction package that oversells itself is worse than no package.

1. **Jaccard is not produced by these two scripts.** The corrected row in the note also reports Jaccard (`0.2050 ± 0.0583`). `LDL_algorithm/metrics.py` defines no Jaccard function and neither script calls one, so that value comes from a run that is not part of this repository.
2. **`PCA(243)` for JAFFE is arithmetically impossible.** The note states that image features were reduced to 243 (JAFFE) and 168 (Emotion6) dimensions. With a 70/30 split of 213 images there are 149 training samples, so the maximum admissible `n_components` is 149 — which is exactly what the code uses. The 243 in the note cannot have come from this pipeline.
3. **The two datasets do not share one implementation.** JAFFE uses `LDL_algorithm/algorithm/lrr.py::LDL_LRR_1`; Emotion6 uses `LDL_algorithm/algorithm/_ldl_lrr.py::LDL_LRR`. The classes are similar but not identical, so cross-dataset comparisons inherit that difference.
4. **Label spaces differ in size** (6 vs 7), which matters for KL, Intersection and Jaccard, all of which are computed between model predictions and explanation outputs of the same width but not across datasets.

## 7. Verification status

Smoke-tested on 2026-12-08 with the modern stack listed in §1: the JAFFE pipeline loads all 213 images, fits, predicts, explains one test image and scores it (Chebyshev 9e-6, Cosine 1.0000); the Emotion6 pipeline loads, fits and predicts on a 360-image subset. The full 10-repetition runs were not repeated here.

## 8. Attribution

- The image explanation code under `code/GLIME/` derives from **GLIME: General, Stable and Local LIME Explanation** (NeurIPS 2023, spotlight), itself adapted from [LIME](https://github.com/marcotcr/lime), and is redistributed here in modified form for reproduction only.
- `code/LDL_algorithm/` is the label distribution learning toolbox used by the original project.
- The note itself (`note/`) is original work.

If you reuse this repository, cite the original GLIME and LIME papers alongside the note.
