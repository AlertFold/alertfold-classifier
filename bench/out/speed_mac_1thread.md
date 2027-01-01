# Single-Thread CPU ONNX Speed Benchmark

- Host: `Apple M4 Max` (`arm64`, `16` cores, `Darwin`)
- Settings: `threads=1`, `alerts=150`, `warmup=25`, `runs=1`, `max_length=256`

| Model | Params | FP32 MB | FP32 p50 (ms) | FP32 p95 | FP32 /s | INT8 MB | INT8 p50 (ms) | INT8 p95 | INT8 /s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MongoDB/mdbr-leaf-mt` | 22.7M | 86.2 | **1.99** | 4.96 | 390.9 | 21.8 | **1.84** | 5.28 | 410.8 |
| `jhu-clsp/ettin-encoder-17m` | 16.8M | 64.2 | **1.19** | 2.75 | 674.7 | 16.3 | **1.23** | 2.97 | 663.1 |
| `jhu-clsp/ettin-encoder-32m` | 31.9M | 121.8 | **2.62** | 6.17 | 301.3 | 30.8 | **2.48** | 6.25 | 319.1 |
| `ibm-granite/granite-embedding-small-english-r2` | 47.7M | 182.1 | **4.79** | 11.28 | 164.1 | 45.9 | **4.16** | 10.99 | 188.8 |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | 97.4M | 372.0 | **4.57** | 10.17 | 175.7 | 93.4 | **3.54** | 8.92 | 218.9 |
| `ibm-granite/granite-embedding-english-r2` | 149.0M | 569.0 | **15.04** | 34.5 | 52.0 | 143.0 | **11.25** | 28.71 | 70.4 |
