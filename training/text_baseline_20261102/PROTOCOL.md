# Independent text baseline: frozen protocol, 2026-11-02

Purpose: test whether the stage effect survives removal of the MRDF fusion and reconstruction architecture. This is an independently implemented mean-pooling MLP, not a reproduction of a published multimodal model.

Reuse the frozen MOSI data, BERT revision, masks, 3 seeds (4101–4103), batch size, 120 epochs, optimizer and learning-rate budget from mosi_stage_20261019. Pool observed BERT positions (including observed special tokens) before a 768→64 GELU/dropout MLP and independent 3-class and scalar regression heads. No audio/vision inputs, reconstruction or consistency losses. Use weighted CE + 0.8 Huber. Same paired minibatch orders and clean/missing schedule. Select minimum mean validation MAE across clean, post-30%, pre-UNK-30%, averaging 3 windows. Freeze all six models before test evaluation. No hyperparameter selection using test results; MOSI test has already been examined in the parent study, so this extension is not an unseen confirmatory test.

Evaluate each selected model at both stages, 10/30/50%, 3 windows, plus clean. Preserve per-sample predictions and seed-level metrics. Report seed variability separately from source-video paired bootstrap intervals. This experiment alone does not establish cross-dataset generality or replication by a public multimodal method.

Preflight: identical initialization and schedule within each seed; pooled features exactly reproduce direct masked pooling; all unavailable positions excluded; finite forward/backward. Keep all parent artifacts unchanged. No claimed results until execution completes.
