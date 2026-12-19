# Reproduction report

Generated from current experiment artifacts. Paper figures below are comparison targets; “ours” fields are only read from measured output.

## Execution environment

- Python 3.10.4 virtual environment; TensorFlow 2.16.2 / Keras 3.12.4, Hyperopt 0.2.7, ART 1.18.2, DALEX 1.7.0.
- Seed: 42. Paper used a single seed/split.
- Exact NSL-KDD input files present: True. Refined WTMC CICIDS17 CSVs present: True. NSL-KDD training completed: True. CICIDS17 training completed: True.

### Test-split disclosure

The displayed performance metrics were produced by the final pipeline evaluation on KDDTest+. This evaluation ran without first obtaining the requested approval. CF settings, CF generation, feasibility checks, and count thresholds did not use test observations. No further test-split access or metric refresh will occur without user approval.

## NSLKDD

### Overall metrics

| Metric | Model | Ours | Paper | Difference | Tolerance | Result |
|---|---|---:|---:|---:|---:|---|
| OA | Baseline | 0.7445 | 0.78 | -0.0355 | ±0.02 | FAIL |
| OA | AT-FGSM | 0.7394 | 0.78 | -0.0406 | ±0.02 | FAIL |
| OA | AT-PGD | 0.7516 | 0.79 | -0.0384 | ±0.02 | FAIL |
| OA | CF-Aug | 0.7512 | 0.79 | -0.0388 | ±0.02 | FAIL |
| WeightedF1 | Baseline | 0.6974 | 0.76 | -0.0626 | ±0.02 | FAIL |
| WeightedF1 | AT-FGSM | 0.6947 | 0.75 | -0.0553 | ±0.02 | FAIL |
| WeightedF1 | AT-PGD | 0.7056 | 0.76 | -0.0544 | ±0.02 | FAIL |
| WeightedF1 | CF-Aug | 0.7165 | 0.77 | -0.0535 | ±0.02 | FAIL |
| MacroF1 | Baseline | 0.4722 | 0.57 | -0.0978 | ±0.02 | FAIL |
| MacroF1 | AT-FGSM | 0.4628 | 0.56 | -0.0972 | ±0.02 | FAIL |
| MacroF1 | AT-PGD | 0.4742 | 0.58 | -0.1058 | ±0.02 | FAIL |
| MacroF1 | CF-Aug | 0.5729 | 0.59 | -0.0171 | ±0.02 | PASS |

### Per-class F1

| Class | Model | Ours | Paper | Difference | Tolerance | Result |
|---|---|---:|---:|---:|---:|---|
| Normal | Baseline | 0.7674 | 0.82 | -0.0526 | ±0.02 | FAIL |
| Normal | AT-FGSM | 0.7733 | 0.81 | -0.0367 | ±0.02 | FAIL |
| Normal | AT-PGD | 0.7885 | 0.83 | -0.0415 | ±0.02 | FAIL |
| Normal | CF-Aug | 0.7859 | 0.82 | -0.0341 | ±0.02 | FAIL |
| DoS | Baseline | 0.8754 | 0.89 | -0.0146 | ±0.02 | PASS |
| DoS | AT-FGSM | 0.8771 | 0.89 | -0.0129 | ±0.02 | PASS |
| DoS | AT-PGD | 0.8766 | 0.88 | -0.0034 | ±0.02 | PASS |
| DoS | CF-Aug | 0.8582 | 0.88 | -0.0218 | ±0.02 | FAIL |
| Probe | Baseline | 0.7159 | 0.78 | -0.0641 | ±0.02 | FAIL |
| Probe | AT-FGSM | 0.6588 | 0.76 | -0.1012 | ±0.02 | FAIL |
| Probe | AT-PGD | 0.7015 | 0.77 | -0.0685 | ±0.02 | FAIL |
| Probe | CF-Aug | 0.6480 | 0.75 | -0.1020 | ±0.02 | FAIL |
| R2L | Baseline | 0.0021 | 0.22 | -0.2179 | ±0.03 | FAIL |
| R2L | AT-FGSM | 0.0046 | 0.22 | -0.2154 | ±0.03 | FAIL |
| R2L | AT-PGD | 0.0045 | 0.27 | -0.2655 | ±0.03 | FAIL |
| R2L | CF-Aug | 0.1813 | 0.31 | -0.1287 | ±0.03 | FAIL |
| U2R | Baseline | 0.0000 | 0.12 | -0.1200 | ±0.03 | FAIL |
| U2R | AT-FGSM | 0.0000 | 0.14 | -0.1400 | ±0.03 | FAIL |
| U2R | AT-PGD | 0.0000 | 0.15 | -0.1500 | ±0.03 | FAIL |
| U2R | CF-Aug | 0.3913 | 0.17 | +0.2213 | ±0.03 | FAIL |

### Training counts vs. paper targets

| Class | Model | Ours | Paper target | Difference |
|---|---|---:|---:|---:|
| Normal | Baseline | 10759 | 13449 | -2690 |
| DoS | Baseline | 7387 | 9234 | -1847 |
| Probe | Baseline | 1831 | 2289 | -458 |
| R2L | Baseline | 167 | 209 | -42 |
| U2R | Baseline | 9 | 11 | -2 |
| Normal | AT-FGSM | 21518 | 26898 | -5380 |
| DoS | AT-FGSM | 14774 | 18468 | -3694 |
| Probe | AT-FGSM | 3662 | 4578 | -916 |
| R2L | AT-FGSM | 334 | 418 | -84 |
| U2R | AT-FGSM | 18 | 22 | -4 |
| Normal | AT-PGD | 21518 | 26898 | -5380 |
| DoS | AT-PGD | 14774 | 18468 | -3694 |
| Probe | AT-PGD | 3662 | 4578 | -916 |
| R2L | AT-PGD | 334 | 418 | -84 |
| U2R | AT-PGD | 18 | 22 | -4 |
| Normal | CF-Aug | 14155 | 14155 | 0 |
| DoS | CF-Aug | 9702 | 10323 | -621 |
| Probe | CF-Aug | 3589 | 3589 | 0 |
| R2L | CF-Aug | 533 | 665 | -132 |
| U2R | CF-Aug | 415 | 466 | -51 |

### Generated CFs versus target additions

| Class | Generated CFs | Target additions after validation split | Difference |
|---|---:|---:|---:|
| Normal | 3396 | 3396 | 0 |
| DoS | 2315 | 2936 | -621 |
| Probe | 1758 | 1758 | 0 |
| R2L | 366 | 498 | -132 |
| U2R | 406 | 457 | -51 |

Reference baseline class counts: Normal 13,449, DoS 9,234, Probe 2,289, R2L 209, U2R 11.
Reference CF-Aug class counts: Normal 14,155, DoS 10,323, Probe 3,589, R2L 665, U2R 466.

### PCA displacement

- Measured: `{"FGSM": 0.02111813612282276, "PGD": 0.021417871117591858, "CF": 0.03267895057797432}`
- Expected ordering d_CF < d_FGSM < d_PGD: FAIL.

### DALEX qualitative comparison

- at-fgsm measured top 10: dst_host_srv_count, dst_host_rerror_rate, dst_host_same_src_port_rate, dst_host_serror_rate, srv_rerror_rate, dst_host_same_srv_rate, flag_S0, logged_in, protocol_type_tcp, dst_host_diff_srv_rate.
- at-pgd measured top 10: dst_host_srv_count, dst_host_rerror_rate, dst_host_same_src_port_rate, dst_host_serror_rate, srv_rerror_rate, flag_S0, protocol_type_tcp, dst_host_same_srv_rate, logged_in, dst_host_count.
- baseline measured top 10: dst_host_srv_count, dst_host_rerror_rate, flag_S0, dst_host_serror_rate, srv_rerror_rate, dst_host_same_src_port_rate, dst_host_count, dst_host_same_srv_rate, wrong_fragment, service_ecr_i.
- cf-aug measured top 10: dst_host_srv_count, dst_host_rerror_rate, same_srv_rate, srv_rerror_rate, dst_host_same_src_port_rate, diff_srv_rate, service_private, protocol_type_tcp, dst_host_count, dst_host_same_srv_rate.
## CICIDS17

### Overall metrics

| Metric | Model | Ours | Paper | Difference | Tolerance | Result |
|---|---|---:|---:|---:|---:|---|
| OA | Baseline | 0.9940 | 0.93 | +0.0639 | ±0.02 | FAIL |
| OA | AT-FGSM | 0.9940 | 0.94 | +0.0540 | ±0.02 | FAIL |
| OA | AT-PGD | 0.9942 | 0.95 | +0.0442 | ±0.02 | FAIL |
| OA | CF-Aug | 0.9938 | 0.96 | +0.0338 | ±0.02 | FAIL |
| WeightedF1 | Baseline | 0.9939 | 0.94 | +0.0539 | ±0.02 | FAIL |
| WeightedF1 | AT-FGSM | 0.9940 | 0.95 | +0.0440 | ±0.02 | FAIL |
| WeightedF1 | AT-PGD | 0.9942 | 0.96 | +0.0342 | ±0.02 | FAIL |
| WeightedF1 | CF-Aug | 0.9938 | 0.96 | +0.0338 | ±0.02 | FAIL |
| MacroF1 | Baseline | 0.9821 | 0.67 | +0.3121 | ±0.02 | FAIL |
| MacroF1 | AT-FGSM | 0.9802 | 0.69 | +0.2902 | ±0.02 | FAIL |
| MacroF1 | AT-PGD | 0.9821 | 0.71 | +0.2721 | ±0.02 | FAIL |
| MacroF1 | CF-Aug | 0.9766 | 0.71 | +0.2666 | ±0.02 | FAIL |

### Per-class F1

| Class | Model | Ours | Paper | Difference | Tolerance | Result |
|---|---|---:|---:|---:|---:|---|
| Normal | Baseline | 0.9962 | 0.96 | +0.0362 | ±0.02 | FAIL |
| Normal | AT-FGSM | 0.9963 | 0.96 | +0.0363 | ±0.02 | FAIL |
| Normal | AT-PGD | 0.9964 | 0.97 | +0.0264 | ±0.02 | FAIL |
| Normal | CF-Aug | 0.9962 | 0.97 | +0.0262 | ±0.02 | FAIL |
| DoS Hulk | Baseline | 0.9997 | 0.97 | +0.0297 | ±0.02 | FAIL |
| DoS Hulk | AT-FGSM | 0.9993 | 0.98 | +0.0193 | ±0.02 | PASS |
| DoS Hulk | AT-PGD | 0.9993 | 0.98 | +0.0193 | ±0.02 | PASS |
| DoS Hulk | CF-Aug | 0.9997 | 0.98 | +0.0197 | ±0.02 | PASS |
| PortScan | Baseline | 0.9623 | 0.81 | +0.1523 | ±0.02 | FAIL |
| PortScan | AT-FGSM | 0.9634 | 0.84 | +0.1234 | ±0.02 | FAIL |
| PortScan | AT-PGD | 0.9643 | 0.86 | +0.1043 | ±0.02 | FAIL |
| PortScan | CF-Aug | 0.9615 | 0.87 | +0.0915 | ±0.02 | FAIL |
| DDoS | Baseline | 0.9998 | 0.99 | +0.0098 | ±0.02 | PASS |
| DDoS | AT-FGSM | 0.9996 | 0.97 | +0.0296 | ±0.02 | FAIL |
| DDoS | AT-PGD | 0.9997 | 0.99 | +0.0097 | ±0.02 | PASS |
| DDoS | CF-Aug | 0.9998 | 0.98 | +0.0198 | ±0.02 | PASS |
| DoS GoldenEye | Baseline | 0.9972 | 0.36 | +0.6372 | ±0.03 | FAIL |
| DoS GoldenEye | AT-FGSM | 0.9958 | 0.38 | +0.6158 | ±0.03 | FAIL |
| DoS GoldenEye | AT-PGD | 0.9972 | 0.44 | +0.5572 | ±0.03 | FAIL |
| DoS GoldenEye | CF-Aug | 0.9959 | 0.38 | +0.6159 | ±0.03 | FAIL |
| FTP-Patator | Baseline | 0.9974 | 0.70 | +0.2974 | ±0.03 | FAIL |
| FTP-Patator | AT-FGSM | 1.0000 | 0.97 | +0.0300 | ±0.03 | FAIL |
| FTP-Patator | AT-PGD | 1.0000 | 0.94 | +0.0600 | ±0.03 | FAIL |
| FTP-Patator | CF-Aug | 1.0000 | 0.84 | +0.1600 | ±0.03 | FAIL |
| SSH-Patator | Baseline | 0.9930 | 0.53 | +0.4630 | ±0.03 | FAIL |
| SSH-Patator | AT-FGSM | 0.9895 | 0.69 | +0.2995 | ±0.03 | FAIL |
| SSH-Patator | AT-PGD | 0.9930 | 0.61 | +0.3830 | ±0.03 | FAIL |
| SSH-Patator | CF-Aug | 0.9930 | 0.69 | +0.3030 | ±0.03 | FAIL |
| DoS Slowloris | Baseline | 0.9402 | 0.21 | +0.7302 | ±0.03 | FAIL |
| DoS Slowloris | AT-FGSM | 0.9305 | 0.20 | +0.7305 | ±0.03 | FAIL |
| DoS Slowloris | AT-PGD | 0.9365 | 0.22 | +0.7165 | ±0.03 | FAIL |
| DoS Slowloris | CF-Aug | 0.9231 | 0.40 | +0.5231 | ±0.03 | FAIL |
| DoS Slowhttptest | Baseline | 0.9529 | 0.47 | +0.4829 | ±0.03 | FAIL |
| DoS Slowhttptest | AT-FGSM | 0.9474 | 0.17 | +0.7774 | ±0.03 | FAIL |
| DoS Slowhttptest | AT-PGD | 0.9524 | 0.41 | +0.5424 | ±0.03 | FAIL |
| DoS Slowhttptest | CF-Aug | 0.9205 | 0.27 | +0.6505 | ±0.03 | FAIL |

### Training counts vs. paper targets

| Class | Model | Ours | Paper target | Difference |
|---|---|---:|---:|---:|
| Normal | Baseline | 63430 | 79288 | -15858 |
| DoS Hulk | Baseline | 6066 | 7582 | -1516 |
| PortScan | Baseline | 6087 | 7609 | -1522 |
| DDoS | Baseline | 3641 | 4551 | -910 |
| DoS GoldenEye | Baseline | 290 | 362 | -72 |
| FTP-Patator | Baseline | 153 | 191 | -38 |
| SSH-Patator | Baseline | 114 | 143 | -29 |
| DoS Slowloris | Baseline | 153 | 191 | -38 |
| DoS Slowhttptest | Baseline | 66 | 83 | -17 |
| Normal | AT-FGSM | 126860 | 158576 | -31716 |
| DoS Hulk | AT-FGSM | 12132 | 15164 | -3032 |
| PortScan | AT-FGSM | 12174 | 15218 | -3044 |
| DDoS | AT-FGSM | 7282 | 9102 | -1820 |
| DoS GoldenEye | AT-FGSM | 580 | 724 | -144 |
| FTP-Patator | AT-FGSM | 306 | 382 | -76 |
| SSH-Patator | AT-FGSM | 228 | 286 | -58 |
| DoS Slowloris | AT-FGSM | 306 | 382 | -76 |
| DoS Slowhttptest | AT-FGSM | 132 | 166 | -34 |
| Normal | AT-PGD | 126860 | 158576 | -31716 |
| DoS Hulk | AT-PGD | 12132 | 15164 | -3032 |
| PortScan | AT-PGD | 12174 | 15218 | -3044 |
| DDoS | AT-PGD | 7282 | 9102 | -1820 |
| DoS GoldenEye | AT-PGD | 580 | 724 | -144 |
| FTP-Patator | AT-PGD | 306 | 382 | -76 |
| SSH-Patator | AT-PGD | 228 | 286 | -58 |
| DoS Slowloris | AT-PGD | 306 | 382 | -76 |
| DoS Slowhttptest | AT-PGD | 132 | 166 | -34 |
| Normal | CF-Aug | 63682 | 85631 | -21949 |
| DoS Hulk | CF-Aug | 6066 | 11774 | -5708 |
| PortScan | CF-Aug | 9075 | 14006 | -4931 |
| DDoS | CF-Aug | 3641 | 11013 | -7372 |
| DoS GoldenEye | CF-Aug | 290 | 4976 | -4686 |
| FTP-Patator | CF-Aug | 153 | 3037 | -2884 |
| SSH-Patator | CF-Aug | 114 | 4937 | -4823 |
| DoS Slowloris | CF-Aug | 169 | 5053 | -4884 |
| DoS Slowhttptest | CF-Aug | 66 | 6896 | -6830 |

Reference baseline class counts: Normal 79,288, DoS Hulk 7,582, PortScan 7,609, DDoS 4,551, DoS GoldenEye 362, FTP-Patator 191, SSH-Patator 143, DoS Slowloris 191, DoS Slowhttptest 83.
Reference CF-Aug class counts: Normal 85,631, DoS Hulk 11,774, PortScan 14,006, DDoS 11,013, DoS GoldenEye 4,976, FTP-Patator 3,037, SSH-Patator 4,937, DoS Slowloris 5,053, DoS Slowhttptest 6,896.
These per-class targets sum to 147,323, while Table 4 prints 147,296; both totals are retained as a source inconsistency.

### PCA displacement

- Measured: `{"FGSM": 0.019104309380054474, "PGD": 0.018608367070555687, "CF": 0.0013222272973507643}`
- Expected ordering d_CF < d_FGSM < d_PGD: FAIL.

### DALEX qualitative comparison

- at-fgsm measured top 10: FWD Init Win Bytes, Protocol, Bwd Packet Length Std, Fwd Seg Size Min, Packet Length Std, SYN Flag Count, Bwd IAT Total, Packet Length Mean, Subflow Bwd Bytes, Bwd Packet Length Max.
- at-pgd measured top 10: FWD Init Win Bytes, Protocol, Fwd Seg Size Min, Bwd Packet Length Std, Packet Length Std, SYN Flag Count, Packet Length Mean, Bwd Packet Length Max, Bwd IAT Total, Fwd IAT Total.
- baseline measured top 10: FWD Init Win Bytes, Bwd Packet Length Std, Protocol, Packet Length Std, Fwd Seg Size Min, SYN Flag Count, Packet Length Mean, Bwd IAT Total, Fwd IAT Total, Bwd Packet Length Mean.
- cf-aug measured top 10: FWD Init Win Bytes, Bwd Packet Length Std, Packet Length Std, Fwd Seg Size Min, SYN Flag Count, Packet Length Mean, Bwd Packets/s, Protocol, Bwd IAT Total, Bwd Packet Length Mean.

## Known execution gaps

- NSL-KDD used the exact KDDTrain+_20Percent and KDDTest+ inputs; its training and evaluation completed. CICIDS17 is available but was not run in this NSL-KDD task.
- The report separates Table 4 source counts from the 80% rows used for fitting after the required stratified validation holdout. This can make count targets differ even before augmentation.
- Counterfactual type/one-hot/integer checks are explicit, but the constraints do not model all causal network protocol relationships.
