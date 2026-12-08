# iJAFFE = JAFFE — note and reproduction code

Companion repository for the note **“iJAFFE = JAFFE: A Note on Dataset Rebranding and Naming Ambiguity, and Misattribution”** (Jia et al., 2025, ICML — dataset naming and Table 2 correction).

| | |
| --- | --- |
| Note (Markdown) | [`note/ijaffe_note.md`](note/ijaffe_note.md) |
| Note (PDF) | [`note/ijaffe_note.pdf`](note/ijaffe_note.pdf) |
| LaTeX source | [`note/ijaffe_note.tex`](note/ijaffe_note.tex) |

## Layout

```
note/                         the note (Markdown, PDF, LaTeX)
code/
├── requirements.txt
├── verify_data.py            checks the dataset layout
├── GLIME/                    LIMELD pipeline
│   ├── limeld_jaffe.py       JAFFE images
│   ├── limeld_emotion6.py    Emotion6 images
│   ├── lime_image.py, lime_base.py, wrappers/, utils/, MultiOutput/
│   ├── jaffed_test/          213 JAFFE TIFFs + newread.xlsx
│   ├── emotion_6/            emotion6.mat + 1980 Emotion6 JPEGs
│   ├── results/              recorded LIMELD logs
│   └── test_result/mse/      output directory for new runs
├── test_jar/                 Jaccard consistency (LIMELD side)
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

## Run

`LDL_algorithm` and the `GLIME.*` imports need `code/` on `PYTHONPATH`.

**LIMELD, JAFFE images**

```bash
cd code/GLIME
PYTHONPATH=.. python limeld_jaffe.py
```

**LIMELD, Emotion6 images**

```bash
cd code/GLIME
PYTHONPATH=.. python limeld_emotion6.py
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

Every script reads `N_ROUNDS` from the environment (default 10), e.g. `N_ROUNDS=3 PYTHONPATH=.. python limeld_jaffe.py`.

## Outputs

| script | writes to |
| --- | --- |
| `GLIME/limeld_jaffe.py` | `GLIME/JAFFE_Q1_{1..N}_LIMELD.npy`, `GLIME/test_result/mse/LIMELD_JAFFE_faithfulness_*.txt` |
| `GLIME/limeld_emotion6.py` | `GLIME/EMOTION6_Q1_{1..N}_LIMELD.npy`, `GLIME/test_result/mse/LIMELD_EMOTION6_faithfulness_*.txt` |
| `test_jar/jaccard_jaffe.py` | `test_jar/results/LIMELD_JAFFE_consistency_jaccard.txt` |
| `test_jar/jaccard_emotion6.py` | `test_jar/results/LIMELD_EMOTION6_consistency_jaccard.txt` |
| `test_lime/pulime_emotion6.py` | `test_lime/results/PULIME_EMOTION6_faithfulness_*.txt` |

Each script appends `mean ± std` per metric to its `.txt` file; delete the file before a clean re-run, otherwise results accumulate. The PULIME script rebuilds the full local prediction as `intercept[label] + Σ weights`, because stock LIME keeps only the last label in `explanation.local_pred`.

Upstream attribution: see [`NOTICE.md`](NOTICE.md).
