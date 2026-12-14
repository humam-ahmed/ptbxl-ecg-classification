# ECG classification on PTB-XL (PyTorch)

## Goal
## Data (PTB-XL 1.0.3, 100 Hz, standard folds 1-8 / 9 / 10)
PTB-XL v1.0.3: 21,799 twelve-lead ECGs from 18,869 patients, used at 100 Hz
(10 s, 1000 samples per lead). Labels are the five diagnostic superclasses
(NORM, MI, STTC, CD, HYP); one ECG can carry several. 411 ECGs with no
diagnostic superclass were excluded, leaving 21,388. I used the official
stratified folds: 1-8 train, 9 validation, 10 test. All ECGs from one patient
are in the same fold. Ages above 89 are stored as 300 in the metadata
(verify against the PhysioNet documentation); I keep them for training and
will treat them as a "90+" group in the subgroup analysis.
## Method
Signals are standardised per lead using the mean and standard deviation of
the training folds only. The model is a small 1D CNN (convolution, batch
normalisation, ReLU, max-pooling, global average pooling, linear head) trained
with binary cross-entropy on logits, the Adam optimiser and batch size 64.
Performance is the per-class area under the receiver operating characteristic
curve (AUROC). The test fold is used once, at the end.
## Results (validation, then test once at the end)
## Subgroup analysis (age, sex)
## Limitations
## How to run