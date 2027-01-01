# Single-Thread CPU ONNX Speed Benchmark

- Host: `AMD EPYC-Rome Processor` (`x86_64`, `4` cores, `Linux`)
- Settings: `threads=1`, `alerts=150`, `warmup=25`, `runs=1`, `max_length=256`

| Model | Params | FP32 MB | FP32 p50 (ms) | FP32 p95 | FP32 /s | INT8 MB | INT8 p50 (ms) | INT8 p95 | INT8 /s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MongoDB/mdbr-leaf-mt` | 22.7M | n/a | **n/a** | n/a | n/a | 21.8 | **8.8** | 26.34 | 86.6 |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | 97.4M | n/a | **n/a** | n/a | n/a | 93.4 | **21.48** | 55.78 | 36.2 |
| `ibm-granite/granite-embedding-english-r2` | 149.0M | n/a | **n/a** | n/a | n/a | 143.0 | **82.78** | 225.8 | 9.4 |
| `ibm-granite/granite-embedding-small-english-r2` | 47.7M | n/a | **n/a** | n/a | n/a | 45.9 | **22.78** | 63.44 | 33.6 |
| `jhu-clsp/ettin-encoder-17m` | 16.8M | n/a | **n/a** | n/a | n/a | 16.3 | **4.35** | 10.87 | 186.3 |
| `jhu-clsp/ettin-encoder-32m` | 31.9M | n/a | **n/a** | n/a | n/a | 30.8 | **11.43** | 29.41 | 69.0 |
