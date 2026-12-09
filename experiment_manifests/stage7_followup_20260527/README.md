# Held-out selection of SRCF weights

The follow-up experiment reused the five Stage 6 branch prediction tables. In each of five rounds, it searched a weight grid with step 0.05 on four OOF folds and applied the selected weights to the remaining fold. Pooling those held-out decisions gives 84.17% Top-4 accuracy. The original Stage 6 selection on all five folds gives 85.83%.

| Held-out metric | Value |
| --- | ---: |
| Top-4 accuracy | 0.841667 |
| Global AUC | 0.901840 |
| Mean subject AUC | 0.885938 |

These results assess selection of the fusion coefficients with the original branch predictions held fixed. The scanner implements this check with the options `--mode rank --step 0.05 --nested`. [Weight search](../../fusion/search_weights_fast.py) · [Stage 6 experiment manifest](../current_best_stage6_freeze_20260527/current_best_manifest.json)
