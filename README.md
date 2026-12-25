# ECG classification on PTB-XL (PyTorch)

## Goal
Can a small 1D CNN trained from scratch on PTB-XL reach a competitive baseline AUROC, and where does it fail across age and sex subgroups?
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
## Results

Validation fold (fold 9), per-class area under the receiver operating characteristic curve (AUROC) averaged over the five superclasses. One run (seed 0) per model.

| Model | Channels | Best validation mean AUROC | Epochs |
|---|---|---|---|
| Baseline 1D CNN | 16, 64 | 0.9167 | 30 |
| Deeper 1D CNN | 16, 64, 128 | 0.9245 | 30 |

The deeper model was slightly better in this run, but it overfits: training loss kept falling while validation loss rose and became unstable after about epoch 15. The final model is therefore trained for 15 epochs, keeping the checkpoint with the best validation mean AUROC. The best-epoch score is chosen on the validation fold, so it is slightly optimistic. The test fold (fold 10) is evaluated once, at the end.

### Test results (fold 10, evaluated once)

Final model: 1D CNN with channels 16, 64, 128, trained for 15 epochs (seed 0), using the checkpoint with the best validation mean AUROC (epoch 10).

| Class | Test AUROC |
|---|---|
| NORM (normal ECG) | 0.941 |
| MI (myocardial infarction) | 0.914 |
| STTC (ST/T-wave change) | 0.922 |
| CD (conduction disturbance) | 0.921 |
| HYP (hypertrophy) | 0.901 |
| **Mean** | **0.920** |

Test mean AUROC (0.920) is slightly below the best validation value (0.9245), as expected, because the validation score was selected as the best epoch. These are single-run results with no confidence intervals, so differences of a few thousandths between classes or models should not be over-interpreted. Training is seeded and was reproducible: the 15-epoch run matched the first 15 epochs of the 30-epoch run exactly.

## Subgroup analysis: sex

Test fold (fold 10): 1,110 male and 1,048 female ECGs. Sex is coded male = 0, female = 1 (Wagner et al., 2020). Values are area under the receiver operating characteristic curve (AUROC) with 95% percentile bootstrap intervals (1,000 resamples; groups resampled independently for the gap).

| Class | Male | Female | Gap (male - female) |
|---|---|---|---|
| NORM | 0.947 [0.934, 0.958] | 0.935 [0.921, 0.948] | 0.012 [-0.006, 0.029] |
| MI | 0.927 [0.912, 0.942] | 0.898 [0.875, 0.919] | 0.029 [0.001, 0.056] |
| STTC | 0.936 [0.919, 0.951] | 0.906 [0.886, 0.925] | 0.031 [0.007, 0.055] |
| CD | 0.933 [0.915, 0.950] | 0.908 [0.883, 0.931] | 0.026 [-0.005, 0.056] |
| HYP | 0.909 [0.884, 0.932] | 0.894 [0.862, 0.924] | 0.015 [-0.025, 0.057] |

The model's AUROC was lower for women in all five classes. The gap interval excludes zero only for STTC and MI (MI only just). With five comparisons and about 1,000 ECGs per group, this is suggestive, not conclusive. I did not investigate why the gap occurs. AUROC measures ranking only, and calibration by sex has not yet been assessed.


## Limitations
## How to run
1. Create a virtual environment and install: `pip install -r requirements.txt`
   (PyTorch CPU build: `pip install torch --index-url https://download.pytorch.org/whl/cpu`)
2. Download PTB-XL 1.0.3 from PhysioNet and extract it to `data/ptb_xl`.
3. Train: `python -m src.train --channels 16 64 128 --epochs 15 --name final`
4. Evaluate on the test fold: `python -m src.evaluate --channels 16 64 128 --name final`