# Corrigendum to: LIMEFLDL: A Local Interpretable Model-Agnostic Explanations Approach for Label Distribution Learning

**Original article:** Jia, X., Li, J., Lu, Y., and Li, W. (2025). LIMEFLDL: A Local Interpretable Model-Agnostic Explanations Approach for Label Distribution Learning. *In Proceedings of the 42nd International Conference on Machine Learning*, 27307–27330. <https://proceedings.mlr.press/v267/jia25d.html>.

The original article contains ambiguity in the description and naming of the JAFFE and Emotion6 datasets and a transcription error in Table 2. The corrections are specified below.

## Dataset nomenclature (Section 4.1 and Table 1)

The designations "JAFFE" and "iJAFFE (Image-JAFFE)" refer to tabular features and images, respectively, derived from the same JAFFE dataset; they do not denote distinct datasets. The same distinction applies to "Emotion6 (Emo)" and "iEmo (Image-Emotion6)." The corresponding entries in Section 4.1 and Table 1 should be named as follows:

| Original designation | Corrected designation |
| --- | --- |
| JAFFE | JAFFE tabular features |
| iJAFFE (Image-JAFFE) | JAFFE images |
| Emotion6 (Emo) | Emotion6 tabular features |
| iEmo (Image-Emotion6) | Emotion6 images |

No numerical entries in Table 1 are changed. The image-derived feature representations were reduced by principal component analysis to match the dimensionalities of the corresponding tabular features (243 for JAFFE and 168 for Emotion6); matching dimensionality does not imply identical representations.

## JAFFE description and label representation (Section 4.1)

JAFFE was developed for research on facial-expression perception and representation, not sentiment mining. It contains images from seven posed-expression categories (six basic expressions and neutral), while its graded semantic ratings cover *six* emotion descriptors: sadness, anger, happiness, disgust, fear, and surprise [1–3]. Thus, neutral is an image category, not a seventh graded-rating dimension.

For the LDL experiments, these six ratings were normalized within each instance. Specifically, if $r_{ik}$ is the rating of the $k$th emotion for instance $i$, the processed label distribution is

$$
d_{ik} = \left(\sum_{\ell=1}^{6} r_{i\ell}\right)^{-1} r_{ik}, \qquad k = 1,\dots,6 .
$$

This is a normalized representation constructed for LDL, rather than the original JAFFE annotation scheme.

## Correction to Table 2

When preparing Table 2, the LIMEFLDL results for JAFFE images (index 7) were inadvertently transcribed into the Emotion6 images row (index 8) under the RBF-LDL-LRR black-box model. The LIMEFLDL values for index 8 should be replaced by the following verified results:

**Replacement for Table 2, index 8 (LIMEFLDL; Emotion6 images; RBF-LDL-LRR)** — *mean ± standard deviation*

| Metric | Corrected value |
| --- | --- |
| Chebyshev | 0.0085 ± 0.0000 |
| Clark | 0.0516 ± 0.0007 |
| Canberra | 0.1062 ± 0.0010 |
| KL | 0.0006 ± 0.0000 |
| Cosine | 0.9995 ± 0.0000 |
| Intersection | 0.9875 ± 0.0001 |
| Jaccard | 0.2050 ± 0.0583 |

All other entries in Table 2 remain unchanged.

## Impact of the corrections

The corrected Table 2 values change the metric-wise comparison for Emotion6 images, with PULIME outperforming LIMEFLDL on most of the reported metrics for that dataset. The results for the tabular datasets and the separately reported experiments in Table 3 are unaffected. The principal findings concerning the tabular datasets and the stability of the explanations therefore remain unchanged.

## References

1. Lyons, M. J., Kamachi, M., and Gyoba, J. *The Japanese Female Facial Expression (JAFFE) Dataset*. Zenodo. <https://doi.org/10.5281/zenodo.14974867>
2. Lyons, M. J., Kamachi, M., and Gyoba, J. (2020). Coding facial expressions with Gabor wavelets (IVC special issue). <https://arxiv.org/abs/2009.05938>
3. Lyons, M. J. (2021). "Excavating AI" re-excavated: Debunking a fallacious account of the JAFFE dataset. <https://arxiv.org/abs/2107.13998>

---

Compiled PDF: [corrigendum.pdf](corrigendum.pdf) · LaTeX source: [corrigendum.tex](corrigendum.tex)
