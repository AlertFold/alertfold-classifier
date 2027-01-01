# Single-Thread CPU ONNX Speed Benchmark

- Host: `Raspberry Pi 5 Model B Rev 1.0` (`aarch64`, `4` cores, `Linux`)
- Settings: `threads=1`, `alerts=150`, `warmup=25`, `runs=1`, `max_length=256`

| Model | Params | FP32 MB | FP32 p50 (ms) | FP32 p95 | FP32 /s | INT8 MB | INT8 p50 (ms) | INT8 p95 | INT8 /s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MongoDB/mdbr-leaf-mt` | 22.7M | n/a | **n/a** | n/a | n/a | 21.8 | **8.65** | 27.38 | 84.8 |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | 97.4M | n/a | **n/a** | n/a | n/a | 93.4 | **20.64** | 57.66 | 36.9 |
| `ibm-granite/granite-embedding-english-r2` | 149.0M | n/a | **n/a** | n/a | n/a | 143.0 | **71.78** | 215.75 | 10.2 |
| `ibm-granite/granite-embedding-small-english-r2` | 47.7M | n/a | **n/a** | n/a | n/a | 45.9 | **22.86** | 67.34 | 32.4 |
| `jhu-clsp/ettin-encoder-17m` | 16.8M | n/a | **n/a** | n/a | n/a | 16.3 | **4.92** | 13.36 | 155.5 |
| `jhu-clsp/ettin-encoder-32m` | 31.9M | n/a | **n/a** | n/a | n/a | 30.8 | **11.56** | 32.56 | 65.2 |
