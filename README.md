# SWEGE

Reference implementation for:

**Stably Irrelevant: Why Explanation Stability Alone Selects the Wrong Features in IoMT Intrusion Detection**

## Contents

- `swege.py`: the methods described in the paper: the Explanation Stability Index and its
  components, the rank standard deviation, median absolute deviation and range, the combined
  score and its aggregate over models, null-column injection and the aggregate empirical
  screen (with the pooled count and the Benjamini-Hochberg comparison), the five selection
  criteria at a fixed budget, Nogueira's subset stability, the SWEGE ensemble with
  class-aligned signed explanation agreement, confidence gating, temperature weighting and
  its grid search, the alternative agreement definitions, the seven ensemble baselines, and
  the SAFE validation.
- `demo.py`: runs the whole pipeline on synthetic three-class data with planted rare flag
  columns that carry no signal. Needs neither benchmark dataset, downloads nothing, and
  finishes in well under a minute on a CPU.

```
pip install -r requirements.txt
python demo.py
```

## Datasets

Both benchmarks are public. IoMT-IND2026 is at IEEE Dataport (10.21227/4kth-1953). The
CICIoMT2024 WiFi-MQTT subset is on Kaggle
(https://www.kaggle.com/datasets/limamateus/cic-iomt-2024-wifi-mqtt), derived from the
CICIoMT2024 corpus of Dadkhah et al. (2024).
