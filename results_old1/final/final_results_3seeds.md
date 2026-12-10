# Final results (3 seeds, mean ± std; test set)


## IR = 100

| Method | Macro-F1 | Tail recall | Accuracy |
|---|---|---|---|
| No augmentation | 0.376 ± 0.013 | 0.002 ± 0.002 | 0.482 ± 0.012 |
| 1.5B attr.-div. + confidence filter | 0.403 ± 0.017 | 0.023 ± 0.010 | 0.510 ± 0.016 |
| 7B attr.-div. + confidence filter | 0.418 ± 0.009 | 0.022 ± 0.008 | 0.521 ± 0.007 |
| Class-balanced loss | 0.473 ± 0.018 | 0.139 ± 0.006 | 0.544 ± 0.016 |
| LDAM | 0.597 ± 0.015 | 0.260 ± 0.018 | 0.648 ± 0.011 |
| Random oversampling | 0.619 ± 0.002 | 0.318 ± 0.024 | 0.659 ± 0.002 |
| EDA | 0.650 ± 0.007 | 0.814 ± 0.008 | 0.691 ± 0.004 |
| Qwen 7B zero-shot | 0.752 ± 0.005 | 0.823 ± 0.017 | 0.767 ± 0.003 |
| Qwen 1.5B zero-shot | 0.762 ± 0.004 | 0.845 ± 0.010 | 0.773 ± 0.004 |
| Qwen 1.5B few-shot | 0.777 ± 0.006 | 0.843 ± 0.006 | 0.787 ± 0.005 |
| Qwen 7B few-shot | 0.787 ± 0.002 | 0.704 ± 0.013 | 0.796 ± 0.001 |
| Qwen 1.5B attribute-diversified | 0.810 ± 0.004 | 0.870 ± 0.008 | 0.815 ± 0.004 |
| Qwen 7B attribute-diversified | 0.815 ± 0.003 | 0.875 ± 0.013 | 0.821 ± 0.004 |
| 7B attr.-div. + oracle filter | 0.818 ± 0.006 | 0.727 ± 0.008 | 0.826 ± 0.006 |
| 1.5B attr.-div. + oracle filter | 0.832 ± 0.008 | 0.737 ± 0.016 | 0.836 ± 0.008 |

## IR = 50

| Method | Macro-F1 | Tail recall | Accuracy |
|---|---|---|---|
| No augmentation | 0.472 ± 0.011 | 0.066 ± 0.018 | 0.566 ± 0.006 |
| Class-balanced loss | 0.583 ± 0.017 | 0.315 ± 0.017 | 0.629 ± 0.018 |
| LDAM | 0.704 ± 0.019 | 0.448 ± 0.030 | 0.732 ± 0.015 |
| Random oversampling | 0.725 ± 0.015 | 0.495 ± 0.022 | 0.748 ± 0.012 |
| EDA | 0.742 ± 0.007 | 0.872 ± 0.010 | 0.764 ± 0.005 |
| Qwen 1.5B attribute-diversified | 0.841 ± 0.008 | 0.897 ± 0.007 | 0.844 ± 0.008 |

## IR = 10

| Method | Macro-F1 | Tail recall | Accuracy |
|---|---|---|---|
| No augmentation | 0.849 ± 0.007 | 0.742 ± 0.021 | 0.853 ± 0.006 |
| Random oversampling | 0.882 ± 0.006 | 0.843 ± 0.016 | 0.883 ± 0.005 |
| Class-balanced loss | 0.883 ± 0.006 | 0.840 ± 0.009 | 0.883 ± 0.006 |
| LDAM | 0.885 ± 0.004 | 0.830 ± 0.005 | 0.886 ± 0.004 |
| EDA | 0.886 ± 0.003 | 0.901 ± 0.005 | 0.887 ± 0.003 |
| Qwen 1.5B attribute-diversified | 0.887 ± 0.002 | 0.905 ± 0.008 | 0.888 ± 0.002 |
