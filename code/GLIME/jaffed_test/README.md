# JAFFE images and ratings

Used by `code/GLIME/limelfdl_jaffe.py` and `code/test_jar/jaccard_jaffe.py`.

- `jaffedbase/` — the 213 TIFFs of the JAFFE database, e.g. `KA.AN1.39.tiff`.
- `newread.xlsx` — the six graded ratings per image (`HAP, SAD, SUR, ANG, DIS,
  FEA`); the scripts take `df.iloc[:, 1:-2]`.

**Download.** Lyons, Kamachi & Gyoba, *The Japanese Female Facial Expression
(JAFFE) Database*, Zenodo, DOI [10.5281/zenodo.14974867](https://doi.org/10.5281/zenodo.14974867).
The record provides `jaffe.zip` (12.3 MB) plus a `README_FIRST.txt` describing
the image set; the archive unpacks to the same `KA.*.tiff` file names used here.

The images are redistributed here for reproducibility; rights remain with the
dataset authors.
