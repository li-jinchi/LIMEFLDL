# Emotion6 images

`combined_images/` contains the 1980 JPEGs used by `limelfdl_emotion6.py` and
`test_lime/pulime_emotion6.py`, named `1.jpg` … `1980.jpg`.

- **Origin.** Emotion6 was introduced in Peng et al., *A Mixed Bag of Emotions:
  Model, Predict, and Transfer Emotion Distributions* (CVPR 2015). The images
  were collected from Flickr; each image carries a seven-bin emotion
  distribution (Ekman's six emotions plus neutral) averaged over annotators.
- **Why they are here.** The dataset has no stable public download any more
  (the Cornell page that used to host it returns 404), and the reproduction
  scripts pair images with the label matrix by position, so the exact files and
  their listing order matter.
- **Rights.** Copyright in the individual photographs remains with the original
  photographers and with the dataset authors. They are included here solely to
  make the numerical claims in `note/` checkable. If you are a rights holder and
  want them removed, open an issue and the folder will be deleted.
- **Order.** Do not rename, sort, or add files. `os.listdir` order is what the
  label matrix `emotion6.mat` was built against.
