# B-factor model performance report

## Summary

The selected model is the finite **best validation checkpoint from epoch 19**. It was evaluated on the held-out test split after training. Test performance was MSE **0.0780**, MAE **0.2036**, RMSE **0.2793**, Pearson correlation **0.593**, and Spearman correlation **0.583**.

The Slurm job completed all 100 epochs, but training and validation metrics became NaN starting at epoch 20. The checkpoint at epoch 19 has finite weights; the final `epoch_last.pt` does not. Use `model_weights/best_validation.pt`, not the final checkpoint.

## Held-out test metrics

| Metric | Result |
|---|---:|
| MSE | 0.078008 |
| MAE | 0.203616 |
| RMSE | 0.279298 |
| Pearson correlation | 0.592651 |
| Spearman correlation | 0.583422 |

![Held-out test metrics](figures/test_metrics.svg)

## Training history

Validation MSE reached its minimum of **0.0840** at epoch 19. Metrics became NaN from epoch 20 through epoch 100. This report shows the finite values through the selected checkpoint and marks the later invalid period.

The training MSE drops sharply at epoch 11, when the data sample was refreshed. That change reflects a new sampled set as well as model updates, so it should not be read as a model-only improvement.

![Training and validation history](figures/training_history.svg)

## Data and run configuration

- Dataset: reproducible random quarter sample, **40,882 of 163,529 PDB entries** (seed 20261213).
- Effective splits: train **12,127 clusters / 110,125 chain entries**; validation **725 / 4,575**; test **731 / 4,024**.
- Preprocessing audit: target alignment and finite-value checks passed for **144,536 of 144,536 chain files**.
- Model: B-factor ProteinMPNN, hidden dimension 128, 3 encoder layers, 3 decoder layers, 48 neighbors.
- Training: 100 epochs, resampled data every 10 epochs, batch size 10,000 tokens, mixed precision enabled.
- Hardware: one NVIDIA H200; Slurm job 16383427 completed in 8h38m.
- Checkpoint: `model_weights/best_validation.pt` from Slurm job 16383427.
- Test metrics: `test_metrics.txt` from Slurm job 16383427.

## Interpretation and limitation

The epoch 19 checkpoint shows moderate positive rank and linear association with held-out targets, with normalized-residue errors summarized above. These are aggregate metrics; they do not show per-protein variation or calibration. The NaN failure after epoch 19 means later epochs did not improve the usable model, and the run should be described as an epoch 19 model selected from a 100-epoch run.
