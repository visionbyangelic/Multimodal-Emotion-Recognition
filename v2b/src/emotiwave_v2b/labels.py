"""Label order for the v2b native-feature task.

I keep the v1 six-class task so the numbers stay comparable in
meaning to v1: Happy, Sad, Anger, Surprise, Disgust, Fear. MOSEI
labels are multi-label (present iff intensity > 0, already binarised
in the feature files). MELD labels start single-label and were mapped
to the same six columns during extraction, with neutral becoming an
all-zero row. An all-zero row is a real example (no emotion present),
never a missing label and never Happy.
"""

EMOTIONS = ["Happy", "Sad", "Anger", "Surprise", "Disgust", "Fear"]

# SAMSEMO label order in the pickle and in label_samsemo columns.
# Anger and Disgust are merged into Anger+ there and Fear is dropped,
# which is why the SAMSEMO check is a five-class check, not six.
SAMSEMO_CLASSES = ["Anger+", "Happiness", "Sadness", "Surprise", "Neutral"]
