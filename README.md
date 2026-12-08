# LIMEFLDL — code, data and a corrigendum

Code and data for the experiments reported in:

> Jia, X., Li, J., Lu, Y., & Li, W. (2025). **LIMEFLDL: A Local Interpretable Model-Agnostic Explanations Approach for Label Distribution Learning.** *Proceedings of the 42nd International Conference on Machine Learning* (ICML), PMLR 267:27307–27330. <https://proceedings.mlr.press/v267/jia25d.html>

**Corrigendum.** The dataset naming in Section 4.1 and Table 1 is ambiguous — `JAFFE` / `iJAFFE` and `Emotion6` / `iEmo` are the tabular and image representations of the *same* two datasets, not four datasets — and Table 2 carries a transcription error in the Emotion6-images row (index 8). The full text is in [`note/`](note): [Markdown](note/README.md), [PDF](note/corrigendum.pdf), [LaTeX](note/corrigendum.tex).

## Layout

```
note/                         corrigendum: Markdown, PDF, LaTeX
code/
├── requirements.txt
├── verify_data.py            checks the dataset layout
├── GLIME/                    LIMEFLDL pipeline
│   ├── limelfdl_jaffe.py     JAFFE images
│   ├── limelfdl_emotion6.py  Emotion6 images
│   ├── lime_image.py, lime_base.py, wrappers/, utils/, MultiOutput/
│   ├── jaffed_test/          213 JAFFE TIFFs + newread.xlsx
│   ├── emotion_6/            emotion6.mat + 1980 Emotion6 JPEGs
│   ├── results/              recorded LIMEFLDL logs
│   └── test_result/mse/      output directory for new runs
├── test_jar/                 Jaccard consistency (LIMEFLDL side)
│   ├── jaccard_jaffe.py, jaccard_emotion6.py
│   └── results/
├── test_lime/                PULIME baseline (stock LIME)
│   ├── pulime_emotion6.py
│   └── results/
└── LDL_algorithm/            LDL models and metrics
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

The pins reproduce the original runs (Python 3.7.16, `torch 1.13.1`, `scikit-learn 1.0.2`, `scikit-image 0.19.3`), so use Python 3.7–3.9. On a newer stack two constraints apply: `scikit-learn < 1.6` (the `LDL_*` estimators have no `__sklearn_tags__`), and `scikit-image` needs the `skimage.future.graph` fallback already present in `utils/generic_utils.py`. The PULIME baseline additionally needs `lime==0.2.0.1` (included in the requirements file).

## Data

Both image sets ship with the repository, so nothing needs downloading.

| | path | count | labels |
| --- | --- | --- | --- |
| JAFFE images | `code/GLIME/jaffed_test/jaffedbase/` | 213 TIFF | `newread.xlsx`, 6 columns (`iloc[:, 1:-2]`) |
| Emotion6 images | `code/GLIME/emotion_6/combined_images/` | 1980 JPEG (`1.jpg` … `1980.jpg`) | `emotion6.mat`, key `labels`, 1980 × 7 |

```bash
cd code && python verify_data.py
```

Images are matched to labels by `os.listdir` order, without sorting: do not rename, add, or delete files in either image folder.

### Where the images come from

- **JAFFE** — Lyons, Kamachi & Gyoba, *The Japanese Female Facial Expression (JAFFE) Database*, Zenodo, DOI [10.5281/zenodo.14974867](https://doi.org/10.5281/zenodo.14974867). The record ships `jaffe.zip` (12.3 MB) next to a `README_FIRST.txt`; unpacking it yields the 213 TIFFs that appear here as `jaffed_test/jaffedbase/KA.AN1.39.tiff` and so on.
- **Emotion6** — Peng et al., *A Mixed Bag of Emotions: Model, Predict, and Transfer Emotion Distributions*, CVPR 2015. Distributed as `Emotion6.zip` (181 MB) from the Cornell lab download page <http://chenlab.ece.cornell.edu/downloads.html>, direct link <http://chenlab.ece.cornell.edu/people/kuanchuan/publications/Emotion6.zip>. That host serves plain HTTP only, so `https://` will fail.
- **Labels** — `emotion6.mat` holds the 168-dimensional features and the 7-bin label distributions that accompany the LDL benchmark release <https://palm.seu.edu.cn/xgeng/LDL/>; `newread.xlsx` holds the six graded JAFFE ratings.

The upstream Emotion6 archive is not numbered the way this repository is. `combined_images/1.jpg … 1980.jpg` is a flattened, numerically ordered copy whose row order matches `emotion6.mat`; rebuilding that folder straight from the original archive will break the pairing.

## Run

`LDL_algorithm` and the `GLIME.*` imports need `code/` on `PYTHONPATH`.

**LIMEFLDL, JAFFE images**

```bash
cd code/GLIME
PYTHONPATH=.. python limelfdl_jaffe.py
```

**LIMEFLDL, Emotion6 images**

```bash
cd code/GLIME
PYTHONPATH=.. python limelfdl_emotion6.py
```

**Jaccard consistency, both image sets**

```bash
cd code/test_jar
PYTHONPATH=.. python jaccard_jaffe.py
PYTHONPATH=.. python jaccard_emotion6.py
```

**PULIME baseline, Emotion6 images**

```bash
cd code/test_lime
PYTHONPATH=.. python pulime_emotion6.py
```

Every script reads `N_ROUNDS` from the environment (default 10), e.g. `N_ROUNDS=3 PYTHONPATH=.. python limelfdl_jaffe.py`.
