# Emotion6 images

`combined_images/` contains the 1980 JPEGs used by `limelfdl_emotion6.py` and
`test_lime/pulime_emotion6.py`, named `1.jpg` … `1980.jpg`.

- **Origin.** Emotion6 was introduced in Peng et al., *A Mixed Bag of Emotions:
  Model, Predict, and Transfer Emotion Distributions* (CVPR 2015). The images
  were collected from Flickr; each image carries a seven-bin emotion
  distribution (Ekman's six emotions plus neutral) averaged over annotators.
- **Download.** The Cornell lab page <http://chenlab.ece.cornell.edu/downloads.html>
  lists *Cornell Emotion6 Image Database*; the archive is
  <http://chenlab.ece.cornell.edu/people/kuanchuan/publications/Emotion6.zip>
  (181 MB). The host serves plain HTTP only — `https://` fails.
- **Ordering.** The upstream archive is not numbered the way this folder is.
  `1.jpg … 1980.jpg` is a flattened, numerically sorted copy whose row order
  matches `emotion6.mat`; rebuilding this folder directly from the original
  archive will misalign images and labels. Do not rename, sort, or add files.
- **What is redistributed here.** The images are included so that the numbers in
  `note/` stay checkable without depending on an external host. Copyright in the
  individual photographs remains with the original photographers and the dataset
  authors; if you are a rights holder and want them removed, open an issue and
  the folder will be deleted.
