# Table 1 reproduction

[服务器短命令](Table1_服务器前置验证.md) · The commands below are the portable alternative.

Run from the checkout with the pinned environment. Use a fresh output directory.
CIFAR_ROOT contains cifar-100-python. PLACES_ROOT contains data_256,
val_256 and the two official lists. Use read-only inputs and a writable model cache.

```bash
python -m fedclip.reproduce experiments/table1.json \
  --data "$CIFAR_ROOT" --places-data "$PLACES_ROOT" \
  --places-train-list "$PLACES_ROOT/Places_LT_train.txt" \
  --places-test-list "$PLACES_ROOT/Places_LT_test.txt" \
  --model-cache "$MODEL_CACHE" --output "$OUT" --execute
python -m fedclip.table1 "$OUT"
```

Omit --execute to preview 32 commands. Each dataset runs FedAvg first.
Its zero-shot predictions are reused for diagnostic counts. Keep the same test
list and image order across trainers. The test split is read only at evaluation.
The runner checks class counts, training imbalance and frequency groups.
Places uses its native imbalance. The generic --imbalance flag only affects CIFAR.
Use LiNeS-0to1 and Balancedness_percent. The 26-row table1.csv includes measured
values, draft references and signed differences in percentage points.
Only compare completed runs. No score is used for model selection.

Reproducing the exact original split, prompts and optimization trajectory
requires original artifacts for comparison. The draft alone cannot establish
that equivalence. Changing package source changes checkpoint signatures.
