# WiFi CSI activity recognition: results summary

Dataset: ESP32-S3 WiFi CSI Human Activity Dataset (2025), Bl4ckd09, CC-BY-4.0, https://huggingface.co/datasets/imPiglet/esp32s3-csi-har-2025

- 80 recordings, 20 per class, 4 classes: lying, sitting, standing, walking
- 34630 packets, 3347 windows of 20 packets (50% overlap), 384 features per window (per-subcarrier mean and std)
- Protocol: grouped 5-fold cross-validation on the recording id (GroupKFold), 5 folds, every window predicted once by a model that never saw its recording
- Environment: python 3.10.12, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2

## Folds

| fold | train windows | test windows | train recordings | test recordings |
|---|---|---|---|---|
| 1 | 2677 | 670 | 64 | 16 |
| 2 | 2678 | 669 | 64 | 16 |
| 3 | 2677 | 670 | 64 | 16 |
| 4 | 2679 | 668 | 64 | 16 |
| 5 | 2677 | 670 | 64 | 16 |

## Mean and standard deviation over the 5 folds

| model | accuracy mean | accuracy std | macro F1 mean | macro F1 std | mean fit (s) |
|---|---|---|---|---|---|
| LogisticRegression | 0.9236 | 0.0545 | 0.9185 | 0.0564 | 0.30 |
| SVM (RBF) | 0.9035 | 0.0381 | 0.8950 | 0.0344 | 0.25 |
| RandomForest | 0.9020 | 0.0343 | 0.8930 | 0.0377 | 6.98 |
| MLP (128) | 0.8973 | 0.0594 | 0.8901 | 0.0584 | 1.60 |
| KNN (k=15) | 0.8653 | 0.0446 | 0.8546 | 0.0412 | 0.05 |

## Per-fold accuracy

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| LogisticRegression | 0.8612 | 0.9865 | 0.9552 | 0.9596 | 0.8552 |
| KNN (k=15) | 0.8507 | 0.9297 | 0.8030 | 0.8428 | 0.9000 |
| RandomForest | 0.9060 | 0.9671 | 0.8776 | 0.8757 | 0.8836 |
| SVM (RBF) | 0.8567 | 0.9626 | 0.8821 | 0.9311 | 0.8851 |
| MLP (128) | 0.8060 | 0.9880 | 0.9045 | 0.9162 | 0.8716 |

## Per-fold macro F1

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| LogisticRegression | 0.8710 | 0.9850 | 0.9482 | 0.9540 | 0.8342 |
| KNN (k=15) | 0.8476 | 0.9141 | 0.8045 | 0.8188 | 0.8880 |
| RandomForest | 0.9014 | 0.9625 | 0.8774 | 0.8598 | 0.8639 |
| SVM (RBF) | 0.8622 | 0.9544 | 0.8799 | 0.9117 | 0.8667 |
| MLP (128) | 0.8129 | 0.9866 | 0.9041 | 0.8961 | 0.8507 |

## Best model on all out-of-fold predictions: LogisticRegression

- accuracy 0.9235, macro precision 0.9175, macro recall 0.9193, macro F1 0.9171
- 3091 of 3347 windows correct

| true \ predicted | lying | sitting | standing | walking |
|---|---|---|---|---|
| lying | 952 | 0 | 8 | 13 |
| sitting | 0 | 856 | 40 | 10 |
| standing | 0 | 41 | 615 | 108 |
| walking | 0 | 0 | 36 | 668 |

Row-normalised (recall per class):

| true \ predicted | lying | sitting | standing | walking |
|---|---|---|---|---|
| lying | 0.978 | 0.000 | 0.008 | 0.013 |
| sitting | 0.000 | 0.945 | 0.044 | 0.011 |
| standing | 0.000 | 0.054 | 0.805 | 0.141 |
| walking | 0.000 | 0.000 | 0.051 | 0.949 |

## Decision support layer

- Rule: a decision is issued when the last N windows of a recording agree on the label and the smallest of their LogisticRegression probabilities is at least tau; otherwise the layer abstains
- Sweep: N in [1, 2, 3, 5], tau from 0.40 to 0.95 in steps of 0.05, scored on the 3027 windows that have at least 4 predecessors in their own recording
- Cost model, an ASSUMPTION and not a measurement: missed event 10, false alarm 1, wrong confident decision 11 = 10 + 1, abstention 1
- Operating point: N = 5, tau = 0.70, coverage 0.8437, accuracy on decided windows 0.9753, false alarms 63 of 2554 decided (0.0247), abstention rate 0.1563, expected cost 0.3852 per window against 0.7922 with no decision layer

| N | tau | coverage | accuracy (decided) | decided | abstained | wrong (decided) | expected cost |
|---|---|---|---|---|---|---|---|
| 1 | 0.40 | 1.0000 | 0.9280 | 3027 | 0 | 218 | 0.7922 |
| 1 | 0.45 | 0.9983 | 0.9289 | 3022 | 5 | 215 | 0.7830 |
| 1 | 0.50 | 0.9947 | 0.9309 | 3011 | 16 | 208 | 0.7611 |
| 1 | 0.55 | 0.9838 | 0.9355 | 2978 | 49 | 192 | 0.7139 |
| 1 | 0.60 | 0.9736 | 0.9376 | 2947 | 80 | 184 | 0.6951 |
| 1 | 0.65 | 0.9613 | 0.9433 | 2910 | 117 | 165 | 0.6383 |
| 1 | 0.70 | 0.9488 | 0.9460 | 2872 | 155 | 155 | 0.6145 |
| 1 | 0.75 | 0.9352 | 0.9477 | 2831 | 196 | 148 | 0.6026 |
| 1 | 0.80 | 0.9171 | 0.9506 | 2776 | 251 | 137 | 0.5808 |
| 1 | 0.85 | 0.9009 | 0.9527 | 2727 | 300 | 129 | 0.5679 |
| 1 | 0.90 | 0.8784 | 0.9560 | 2659 | 368 | 117 | 0.5467 |
| 1 | 0.95 | 0.8256 | 0.9656 | 2499 | 528 | 86 | 0.4870 |
| 2 | 0.40 | 0.9620 | 0.9468 | 2912 | 115 | 155 | 0.6013 |
| 2 | 0.45 | 0.9607 | 0.9474 | 2908 | 119 | 153 | 0.5953 |
| 2 | 0.50 | 0.9574 | 0.9493 | 2898 | 129 | 147 | 0.5768 |
| 2 | 0.55 | 0.9501 | 0.9513 | 2876 | 151 | 140 | 0.5586 |
| 2 | 0.60 | 0.9405 | 0.9526 | 2847 | 180 | 135 | 0.5500 |
| 2 | 0.65 | 0.9283 | 0.9559 | 2810 | 217 | 124 | 0.5223 |
| 2 | 0.70 | 0.9154 | 0.9574 | 2771 | 256 | 118 | 0.5134 |
| 2 | 0.75 | 0.8986 | 0.9585 | 2720 | 307 | 113 | 0.5121 |
| 2 | 0.80 | 0.8811 | 0.9610 | 2667 | 360 | 104 | 0.4969 |
| 2 | 0.85 | 0.8632 | 0.9625 | 2613 | 414 | 98 | 0.4929 |
| 2 | 0.90 | 0.8391 | 0.9657 | 2540 | 487 | 87 | 0.4770 |
| 2 | 0.95 | 0.7826 | 0.9759 | 2369 | 658 | 57 | 0.4245 |
| 3 | 0.40 | 0.9359 | 0.9562 | 2833 | 194 | 124 | 0.5147 |
| 3 | 0.45 | 0.9349 | 0.9565 | 2830 | 197 | 123 | 0.5121 |
| 3 | 0.50 | 0.9326 | 0.9586 | 2823 | 204 | 117 | 0.4926 |
| 3 | 0.55 | 0.9267 | 0.9604 | 2805 | 222 | 111 | 0.4767 |
| 3 | 0.60 | 0.9164 | 0.9614 | 2774 | 253 | 107 | 0.4724 |
| 3 | 0.65 | 0.9019 | 0.9645 | 2730 | 297 | 97 | 0.4506 |
| 3 | 0.70 | 0.8867 | 0.9661 | 2684 | 343 | 91 | 0.4440 |
| 3 | 0.75 | 0.8679 | 0.9669 | 2627 | 400 | 87 | 0.4483 |
| 3 | 0.80 | 0.8503 | 0.9685 | 2574 | 453 | 81 | 0.4440 |
| 3 | 0.85 | 0.8318 | 0.9698 | 2518 | 509 | 76 | 0.4443 |
| 3 | 0.90 | 0.8067 | 0.9730 | 2442 | 585 | 66 | 0.4331 |
| 3 | 0.95 | 0.7519 | 0.9807 | 2276 | 751 | 44 | 0.4080 |
| 5 | 0.40 | 0.8940 | 0.9693 | 2706 | 321 | 83 | 0.4077 |
| 5 | 0.45 | 0.8940 | 0.9693 | 2706 | 321 | 83 | 0.4077 |
| 5 | 0.50 | 0.8933 | 0.9700 | 2704 | 323 | 81 | 0.4011 |
| 5 | 0.55 | 0.8897 | 0.9699 | 2693 | 334 | 81 | 0.4047 |
| 5 | 0.60 | 0.8781 | 0.9714 | 2658 | 369 | 76 | 0.3981 |
| 5 | 0.65 | 0.8603 | 0.9735 | 2604 | 423 | 69 | 0.3905 |
| 5 | 0.70 | 0.8437 | 0.9753 | 2554 | 473 | 63 | 0.3852 |
| 5 | 0.75 | 0.8233 | 0.9751 | 2492 | 535 | 62 | 0.4020 |
| 5 | 0.80 | 0.8057 | 0.9758 | 2439 | 588 | 59 | 0.4087 |
| 5 | 0.85 | 0.7876 | 0.9757 | 2384 | 643 | 58 | 0.4232 |
| 5 | 0.90 | 0.7608 | 0.9787 | 2303 | 724 | 49 | 0.4172 |
| 5 | 0.95 | 0.7086 | 0.9851 | 2145 | 882 | 32 | 0.4077 |

### Operating point

| setting | N | tau | coverage | accuracy (decided) | false alarms (decided) | abstention rate | expected cost |
|---|---|---|---|---|---|---|---|
| operating point  N=5, tau=0.70 | 5 | 0.70 | 0.8437 | 0.9753 | 63 of 2554 = 0.0247 | 0.1563 | 0.3852 |
| no decision layer  N=1, tau=0.40 | 1 | 0.40 | 1.0000 | 0.9280 | 218 of 3027 = 0.0720 | 0.0000 | 0.7922 |
| highest accuracy  N=5, tau=0.95 | 5 | 0.95 | 0.7086 | 0.9851 | 32 of 2145 = 0.0149 | 0.2914 | 0.4077 |

### How the operating point moves with the assumed ratio

| miss : false alarm | N | tau | coverage | accuracy (decided) | expected cost |
|---|---|---|---|---|---|
| 1 : 1 | 2 | 0.50 | 0.9574 | 0.9493 | 0.1397 |
| 2 : 1 | 3 | 0.50 | 0.9326 | 0.9586 | 0.1833 |
| 5 : 1 | 5 | 0.50 | 0.8933 | 0.9700 | 0.2673 |
| 10 : 1 | 5 | 0.70 | 0.8437 | 0.9753 | 0.3852 |
| 20 : 1 | 5 | 0.95 | 0.7086 | 0.9851 | 0.5134 |

## Per-class metrics, best model (out-of-fold)

              precision    recall  f1-score   support

       lying     1.0000    0.9784    0.9891       973
     sitting     0.9543    0.9448    0.9495       906
    standing     0.8798    0.8050    0.8407       764
     walking     0.8360    0.9489    0.8889       704

    accuracy                         0.9235      3347
   macro avg     0.9175    0.9193    0.9171      3347
weighted avg     0.9257    0.9235    0.9234      3347


## Figures

- `figures/fig1_raw_csi_amplitude.png`: raw CSI amplitude heatmap and one subcarrier trace, sitting vs walking
- `figures/fig2_confusion_matrix.png`: confusion matrix of the best model, counts and row-normalised
- `figures/fig3_class_spectra_and_models.png`: mean amplitude spectrum per class and model comparison with fold error bars
- `figures/fig4_pca_scatter.png`: PCA 2D scatter of the window features coloured by class
- `figures/fig5_tsne_scatter.png`: t-SNE 2D scatter of the window features coloured by class
- `figures/fig6_decision_tradeoff.png`: coverage against accuracy on decided windows, and expected cost against tau, for each N

## Single-split reference

An earlier single 80/20 recording-wise holdout on the same pipeline and features gave SVM-RBF accuracy 0.9428 and macro F1 0.9322 on 682 held-out windows. The 5-fold numbers above are the ones to quote.