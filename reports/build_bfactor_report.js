const fs = require('fs');
const path = require('path');

const runDir = process.env.BFAC_RUN_DIR;
if (!runDir) throw new Error('Set BFAC_RUN_DIR to the completed training output directory');
const reportDir = __dirname;
const figureDir = path.join(reportDir, 'figures');
fs.mkdirSync(figureDir, { recursive: true });

const log = fs.readFileSync(path.join(runDir, 'log.txt'), 'utf8');
const metricText = fs.readFileSync(path.join(runDir, 'test_metrics.txt'), 'utf8');
const metrics = Object.fromEntries(metricText.trim().split(/\r?\n/).map(line => {
  const [key, value] = line.split(': ');
  return [key, value];
}));
const epochs = [...log.matchAll(/^epoch:\s*(\d+),.*?train_mse:\s*([^,]+),.*?valid_mse:\s*([^,]+)/gm)]
  .map(([, epoch, train, valid]) => ({ epoch: Number(epoch), train: Number(train), valid: Number(valid) }));
const finiteEpochs = epochs.filter(row => Number.isFinite(row.train) && Number.isFinite(row.valid));
const bestValid = finiteEpochs.reduce((best, row) => row.valid < best.valid ? row : best, finiteEpochs[0]);
const firstNan = epochs.find(row => !Number.isFinite(row.train) || !Number.isFinite(row.valid))?.epoch;
const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const line = (x1, y1, x2, y2, color = '#cbd5e1', width = 1, dash = '') =>
  `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ''}/>`;
const text = (x, y, value, size = 14, color = '#334155', anchor = 'start', weight = 'normal') =>
  `<text x="${x}" y="${y}" font-family="Arial, sans-serif" font-size="${size}" fill="${color}" text-anchor="${anchor}" font-weight="${weight}">${esc(value)}</text>`;

// Training and validation MSE, with independent y scales because their magnitudes differ.
{
  const W = 1000, H = 650;
  const x0 = 105, x1 = 710;
  const x = epoch => x0 + ((epoch - 1) / 18) * (x1 - x0);
  const top = { y0: 105, y1: 275, min: 0.7, max: 2.3 };
  const bottom = { y0: 365, y1: 535, min: 0.07, max: 0.14 };
  const y = (panel, value) => panel.y1 - ((value - panel.min) / (panel.max - panel.min)) * (panel.y1 - panel.y0);
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="#fff"/>`;
  svg += text(40, 42, 'Training history through the best checkpoint', 22, '#0f172a', 'start', 'bold');
  svg += text(40, 68, 'Mean squared error by epoch; lower is better. Panels use separate y-scales.', 14, '#475569');
  for (const [panel, label, ticks] of [[top, 'Train MSE', [0.75, 1.25, 1.75, 2.25]], [bottom, 'Validation MSE', [0.08, 0.10, 0.12, 0.14]]]) {
    for (const tick of ticks) {
      const yy = y(panel, tick);
      svg += line(x0, yy, x1, yy, '#e2e8f0');
      svg += text(x0 - 12, yy + 5, tick.toFixed(tick < 1 ? 2 : 1), 12, '#64748b', 'end');
    }
    svg += line(x0, panel.y0, x0, panel.y1, '#64748b');
    svg += line(x0, panel.y1, x1, panel.y1, '#64748b');
    svg += text(40, (panel.y0 + panel.y1) / 2, label, 14, '#334155', 'middle', 'bold');
  }
  for (const tick of [1, 5, 10, 15, 19]) {
    const xx = x(tick);
    svg += line(xx, bottom.y1, xx, bottom.y1 + 5, '#64748b');
    svg += text(xx, bottom.y1 + 23, String(tick), 12, '#64748b', 'middle');
  }
  svg += text((x0 + x1) / 2, 585, 'Epoch', 14, '#334155', 'middle');
  const series = (key, panel, color) => {
    const pts = finiteEpochs.map(row => `${x(row.epoch).toFixed(1)},${y(panel, row[key]).toFixed(1)}`).join(' ');
    let s = `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`;
    for (const row of finiteEpochs) s += `<circle cx="${x(row.epoch).toFixed(1)}" cy="${y(panel, row[key]).toFixed(1)}" r="3.2" fill="${color}"/>`;
    return s;
  };
  svg += series('train', top, '#2563eb');
  svg += series('valid', bottom, '#d97706');
  const best = finiteEpochs.find(row => row.epoch === Number(metrics.best_epoch));
  if (best) {
    svg += `<circle cx="${x(best.epoch)}" cy="${y(bottom, best.valid)}" r="7" fill="none" stroke="#b45309" stroke-width="2.5"/>`;
    svg += text(x(best.epoch) - 5, y(bottom, best.valid) - 13, 'best', 12, '#92400e', 'end', 'bold');
  }
  svg += line(750, 105, 750, 535, '#dc2626', 2, '5 5');
  svg += text(775, 190, `Epoch ${firstNan ?? '20'} onward`, 16, '#991b1b', 'start', 'bold');
  svg += text(775, 218, 'logged metrics are NaN', 14, '#991b1b');
  svg += text(775, 258, 'The model selected at epoch 19', 13, '#475569');
  svg += text(775, 279, 'has finite weights.', 13, '#475569');
  svg += `<rect x="760" y="550" width="16" height="4" rx="2" fill="#2563eb"/>${text(783, 556, 'Training', 13)}`;
  svg += `<rect x="865" y="550" width="16" height="4" rx="2" fill="#d97706"/>${text(888, 556, 'Validation', 13)}`;
  svg += '</svg>';
  fs.writeFileSync(path.join(figureDir, 'training_history.svg'), svg);
}

// Held-out test metrics. Keep error and correlation panels separate to avoid mixing scales.
{
  const W = 1000, H = 440;
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect width="100%" height="100%" fill="#fff"/>`;
  svg += text(40, 42, `Held-out test performance (best checkpoint: epoch ${metrics.best_epoch})`, 22, '#0f172a', 'start', 'bold');
  const bars = (x0, x1, yTop, labels, values, max, title, color, ticks) => {
    svg += text(x0, yTop - 28, title, 16, '#334155', 'start', 'bold');
    const labelWidth = 78, chartX = x0 + labelWidth, chartW = x1 - chartX - 35;
    const barH = 25, gap = 48;
    for (const tick of ticks) {
      const xx = chartX + tick / max * chartW;
      svg += line(xx, yTop - 5, xx, yTop + labels.length * gap - 16, '#e2e8f0');
      svg += text(xx, yTop + labels.length * gap + 7, tick.toFixed(tick < 1 ? 1 : 0), 12, '#64748b', 'middle');
    }
    labels.forEach((label, i) => {
      const yy = yTop + i * gap;
      const value = values[i];
      svg += text(x0, yy + 18, label, 13, '#334155');
      svg += `<rect x="${chartX}" y="${yy}" width="${Math.max(0, value / max * chartW)}" height="${barH}" rx="4" fill="${color}"/>`;
      svg += text(chartX + value / max * chartW + 8, yy + 18, value.toFixed(3), 13, '#0f172a', 'start', 'bold');
    });
    svg += text(chartX + chartW / 2, yTop + labels.length * gap + 30, 'Metric value', 12, '#64748b', 'middle');
  };
  bars(45, 500, 145, ['MSE', 'MAE', 'RMSE'], [Number(metrics.test_mse), Number(metrics.test_mae), Number(metrics.test_rmse)], 0.32, 'Prediction error', '#2563eb', [0, 0.1, 0.2, 0.3]);
  bars(555, 965, 145, ['Pearson r', 'Spearman ρ'], [Number(metrics.test_pearson), Number(metrics.test_spearman)], 1, 'Correlation', '#0f766e', [0, 0.25, 0.5, 0.75, 1]);
  svg += text(45, 390, 'MSE is squared error; MAE and RMSE are in normalized B-factor units.', 13, '#475569');
  svg += '</svg>';
  fs.writeFileSync(path.join(figureDir, 'test_metrics.svg'), svg);
}

const report = `# B-factor model performance report

## Summary

The selected model is the finite **best validation checkpoint from epoch ${metrics.best_epoch}**. It was evaluated on the held-out test split after training. Test performance was MSE **${Number(metrics.test_mse).toFixed(4)}**, MAE **${Number(metrics.test_mae).toFixed(4)}**, RMSE **${Number(metrics.test_rmse).toFixed(4)}**, Pearson correlation **${Number(metrics.test_pearson).toFixed(3)}**, and Spearman correlation **${Number(metrics.test_spearman).toFixed(3)}**.

The Slurm job completed all 100 epochs, but training and validation metrics became NaN starting at epoch ${firstNan}. The checkpoint at epoch ${metrics.best_epoch} has finite weights; the final \`epoch_last.pt\` does not. Use \`model_weights/best_validation.pt\`, not the final checkpoint.

## Held-out test metrics

| Metric | Result |
|---|---:|
| MSE | ${Number(metrics.test_mse).toFixed(6)} |
| MAE | ${Number(metrics.test_mae).toFixed(6)} |
| RMSE | ${Number(metrics.test_rmse).toFixed(6)} |
| Pearson correlation | ${Number(metrics.test_pearson).toFixed(6)} |
| Spearman correlation | ${Number(metrics.test_spearman).toFixed(6)} |

![Held-out test metrics](figures/test_metrics.svg)

## Training history

Validation MSE reached its minimum of **${bestValid.valid.toFixed(4)}** at epoch ${bestValid.epoch}. Metrics became NaN from epoch ${firstNan} through epoch 100. This report shows the finite values through the selected checkpoint and marks the later invalid period.

The training MSE drops sharply at epoch 11, when the data sample was refreshed. That change reflects a new sampled set as well as model updates, so it should not be read as a model-only improvement.

![Training and validation history](figures/training_history.svg)

## Data and run configuration

- Dataset: reproducible random quarter sample, **40,882 of 163,529 PDB entries** (seed 20261213).
- Effective splits: train **12,127 clusters / 110,125 chain entries**; validation **725 / 4,575**; test **731 / 4,024**.
- Preprocessing audit: target alignment and finite-value checks passed for **144,536 of 144,536 chain files**.
- Model: B-factor ProteinMPNN, hidden dimension 128, 3 encoder layers, 3 decoder layers, 48 neighbors.
- Training: 100 epochs, resampled data every 10 epochs, batch size 10,000 tokens, mixed precision enabled.
- Hardware: one NVIDIA H200; Slurm job 16383427 completed in 8h38m.
- Checkpoint: \`model_weights/best_validation.pt\` from Slurm job 16383427.
- Test metrics: \`test_metrics.txt\` from Slurm job 16383427.

## Interpretation and limitation

The epoch 19 checkpoint shows moderate positive rank and linear association with held-out targets, with normalized-residue errors summarized above. These are aggregate metrics; they do not show per-protein variation or calibration. The NaN failure after epoch 19 means later epochs did not improve the usable model, and the run should be described as an epoch 19 model selected from a 100-epoch run.
`;
fs.writeFileSync(path.join(reportDir, 'bfactor_model_performance.md'), report);
console.log(`Wrote ${path.join(reportDir, 'bfactor_model_performance.md')}`);
