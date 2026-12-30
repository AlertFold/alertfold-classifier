# Head-to-Head Benchmark: `alertfold-classifier:0.0.1` vs `ettin17m_v2_prepanel_anchored`

## Models & Footprint

| Model | Backbone | Quant / ONNX Size | Tokenizer Size | Max Len | Temp `T` | ORT 1-thread (5,104 rows) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `0.0.1` (`ghcr.io/alertfold/alertfold-classifier:0.0.1`) | `MongoDB/mdbr-leaf-mt` | 52.15 MB | 0.68 MB | 128 | 1.000 | 22.93s |
| `ettin17m_v2_prepanel_anchored` | `jhu-clsp/ettin-encoder-17m` | 27.70 MB | 3.42 MB | 256 | 0.8352 | 13.78s |

- **0.0.1 Docker HTTP parity (`--cpus=1 --memory=512m`):** `0/292` mismatches, `max_prob_diff=2e-06`, HTTP latency `p50=12.74ms / p95=24.19ms / p99=32.87ms`.
- **Overlap check (292-alert vs `v1/train_templates.jsonl`):** `hash_overlap=25`, `exact_text_overlap=24` ({'kube-prometheus': 11, 'cloud-incidents': 14}).
- **Overlap check (`test_templates.jsonl` vs `0.0.1` train.jsonl):** `template_hash_overlap=13`, `exact_text_overlap=13`.

## 1. Original 292-Alert Test Set (6 Natures, `also` Secondary Natures on 23 Rows)

> `ettin17m_v2_prepanel_anchored` predicted `none` on **8/292** alerts in raw 7-nature mode.

| Model / View | Acc (Strict) | Acc (Lenient) | Macro F1 (Strict) | Macro F1 (Lenient) | `cov@0.80` | `acc@0.80` (S / L) | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0.1` (`mdbr-leaf-mt`, 6-nature) | 0.8870 | 0.9075 | 0.8799 | 0.9017 | 82.9% | 0.9628 / 0.9752 | 0.0620 | 0.1631 |
| `v2_prepanel_anchored` (6-nature renorm) | 0.7089 | 0.7295 | 0.6844 | 0.6989 | 56.5% | 0.8424 / 0.8667 | 0.0927 | 0.4039 |
| `v2_prepanel_anchored` (raw 7-nature) | 0.6952 | 0.7158 | 0.5846 | 0.5972 | 52.4% | 0.8366 / 0.8627 | 0.0920 | 0.4189 |

### Per-Nature F1 on 292-Alert Set (6-Nature)

| Nature | Sup | `0.0.1` F1 (P / R) | `v2_prepanel_anchored` 6-nat F1 (P / R) | Delta F1 |
| --- | ---: | ---: | ---: | ---: |
| `outage` | 40 | 0.7568 (0.824/0.700) | 0.5000 (0.528/0.475) | -0.2568 |
| `degradation` | 74 | 0.8993 (0.893/0.905) | 0.7702 (0.713/0.838) | -0.1291 |
| `security` | 61 | 0.8926 (0.900/0.885) | 0.7273 (0.733/0.721) | -0.1653 |
| `vulnerability` | 39 | 0.9315 (1.000/0.872) | 0.5797 (0.667/0.513) | -0.3518 |
| `update` | 48 | 0.9505 (0.906/1.000) | 0.8842 (0.894/0.875) | -0.0663 |
| `task` | 30 | 0.8485 (0.778/0.933) | 0.6452 (0.625/0.667) | -0.2033 |

### Per-Source Strict Accuracy on 292-Alert Set (6-Nature)

| Source | n | `0.0.1` | `v2_prepanel_anchored` (6-nat) | Delta |
| --- | ---: | ---: | ---: | ---: |
| `apa` | 25 | 0.9600 | 0.8400 | -0.1200 |
| `cloud-incidents` | 25 | 0.8400 | 0.7600 | -0.0800 |
| `falco` | 25 | 1.0000 | 0.8800 | -0.1200 |
| `generated` | 149 | 0.8389 | 0.6107 | -0.2282 |
| `github-advisories` | 25 | 0.9200 | 0.5600 | -0.3600 |
| `kube-prometheus` | 15 | 0.8667 | 0.9333 | +0.0666 |
| `releases` | 28 | 1.0000 | 0.9286 | -0.0714 |

## 2. `data/splits/v1/test_templates.jsonl` (n = 5,104; Non-`none` 6-Nature Subset n = 4,810)

| Model / View | Acc (Strict) | Acc (Lenient) | Macro F1 (Strict) | Macro F1 (Lenient) | `cov@0.80` | `acc@0.80` (S / L) | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.0.1` (6-nat non-`none`, n=4,810) | 0.6593 | 0.6630 | 0.6270 | 0.6307 | 50.5% | 0.8359 / 0.8379 | 0.0798 | 0.4904 |
| `v2_prepanel_anchored` (6-nat renorm, n=4,810) | 0.8911 | 0.8921 | 0.8509 | 0.8519 | 79.9% | 0.9628 / 0.9633 | 0.0109 | 0.1637 |
| `v2_prepanel_anchored` (raw 7-nat, n=5,104) | 0.8728 | 0.8742 | 0.8233 | 0.8251 | 77.4% | 0.9532 / 0.9537 | 0.0081 | 0.1894 |

### Per-Nature F1 on `test_templates.jsonl` (6-Nature Non-`none`, n = 4,810)

| Nature | Sup | `0.0.1` F1 (P / R) | `v2_prepanel_anchored` 6-nat F1 (P / R) | Delta F1 |
| --- | ---: | ---: | ---: | ---: |
| `outage` | 704 | 0.5724 (0.492/0.685) | 0.8351 (0.847/0.824) | +0.2627 |
| `degradation` | 2429 | 0.7280 (0.865/0.629) | 0.9282 (0.917/0.940) | +0.2002 |
| `security` | 743 | 0.7317 (0.765/0.701) | 0.9312 (0.942/0.921) | +0.1995 |
| `vulnerability` | 479 | 0.5845 (0.493/0.718) | 0.8505 (0.824/0.879) | +0.2660 |
| `update` | 152 | 0.6933 (0.649/0.743) | 0.9061 (0.892/0.921) | +0.2128 |
| `task` | 303 | 0.4521 (0.360/0.607) | 0.6544 (0.739/0.588) | +0.2023 |
