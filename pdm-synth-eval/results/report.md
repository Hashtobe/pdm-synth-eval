# PdM Synthetic Data Evaluation Report

**Total Score:** 0.547

## Module Scores

- **statistical**: 0.827
- **temporal**: 0.384
- **utility**: 0.326
- **drift**: 0.975
- **privacy**: 0.448

## Metric Details

### statistical
- ks_mean_stat: score=0.986, raw=0.0144837
- wasserstein_mean: score=0.982, raw=0.0179203
- corr_frobenius: score=0.351, raw=3.69478
- mmd_rbf: score=0.990, raw=0.00207876

### temporal
- acf_l2: score=0.749, raw=0.669116
- fft_mag_l2: score=0.018, raw=1084.9

### utility
- baseline_real: score=0.342, raw=0.341675
- tstr: score=0.259, raw=0.259473
- trts: score=0.377, raw=0.377444

### drift
- windowed_mean_mse: score=0.975, raw=0.00502414

### privacy
- dcr_mean: score=0.731, raw=2.72236
- disc_auc: score=0.164, raw=0.917879
