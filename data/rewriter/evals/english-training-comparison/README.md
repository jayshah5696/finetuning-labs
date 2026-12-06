# English rewriter training comparison

The benchmark uses the same 141 frozen English validation cases for all rows, including 25 long cases. Strict passes combine deterministic checks with GPT-6.1 Sol judgments. These are development-validation diagnostics from a model judge. The [case-level results](case-results.csv) contain the case IDs, modes, and recorded verdicts. The [original five-model evaluation](../english-five-models-20261101/README.md) documents the base models, published adapters, and GPT-6 Luna reference.

| Model and training recipe | Strict passes | Critical-error cases | Long passes |
| --- | ---: | ---: | ---: |
| LFM2.5-230M base | 5/141 (3.5%) | 72 | 0/25 |
| LFM2.5-230M LoRA SFT, 1,979 rows | 64/141 (45.4%) | 60 | 4/25 |
| LFM2.5-350M base | 16/141 (11.3%) | 99 | 0/25 |
| LFM2.5-350M LoRA SFT, 1,979 rows | 80/141 (56.7%) | 49 | 7/25 |
| LFM2.5-350M LoRA SFT, 1,995 rows, loss-selected | 80/141 (56.7%) | 49 | 7/25 |
| LFM2.5-350M matched rank-16 LoRA SFT control, 1,995 rows | 82/141 (58.2%) | 48 | 8/25 |
| LFM2.5-350M repair LoRA SFT, 1,995 + 84 rows | **85/141 (60.3%)** | 48 | 7/25 |
| LFM2.5-350M full-weight SFT, 1,995 rows | 77/141 (54.6%) | 52 | 8/25 |
| LFM2.5-350M continued SFT on DPO chosen rewrites | 79/141 (56.0%) | 52 | 7/25 |
| LFM2.5-350M length-normalized DPO | 40/141 (28.4%) | 97 | 0/25 |
| GPT-6 Luna | **95/141 (67.4%)** | 27 | 9/25 |

Repair SFT gained eight passes and lost five against its matched control. Critical errors stayed at 48. The repair LoRA and Luna both passed 72 cases. Luna alone passed 23, repair LoRA alone passed 13, and both failed 33. Both scored 0/12 on the long expansion subset.

The best local checkpoint is repair LoRA step 250 (adapter weights SHA-256 `2dbeda3b70b657d28947443aee213e3147ccd7238c0df11979d7f0e9029bd05a`). The distinct 1,979-row LoRA is the published 350M adapter in the original five-model evaluation. Full-weight SFT matched the 1,995-row control's training rows and token exposure. It used a lower learning rate, different training hardware and precision, and one seed. DPO and continued SFT both started from repair LoRA step 250, with the same 364 preferred rewrites.

## Anchored DPO early stops

These runs used the separate frozen 89-case dev split. Each trained for eight optimizer updates before evaluation. The omission screen flagged cases from judge critiques and allowed at most 22.

| Checkpoint | Strict passes | Critical-error cases | Omission flags |
| --- | ---: | ---: | ---: |
| Starting repair LoRA | 59/89 | 24 | 17 |
| DPO with chosen-NLL anchor | 54/89 | 29 | 25 |
| Anchored DPO with 96 clause-preservation replacements | 56/89 | 28 | 24 |

Both variants exceeded the omission ceiling and stopped before Phase 2. Neither ran the 141-case benchmark. The clause-preservation run used two extra sourcing rounds after the initial batch missed mode quotas. Those rounds contributed 40 of the 96 replacements. The original anchored run used L4 BF16, and the clause-preservation run used T4 FP16 AMP with an FP32 base, limiting what can be attributed to the dataset change.
