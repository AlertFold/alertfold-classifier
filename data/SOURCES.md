# Sources

| Files | From | Commit | License |
|---|---|---|---|
| `raw/awesome-prometheus-alerts.yml` | [samber/awesome-prometheus-alerts](https://github.com/samber/awesome-prometheus-alerts), Samuel Berthe and contributors | `3848ff456f0b1e9c6cf911249f706b07f4d80961` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| `raw/kp-*.yaml` | [prometheus-operator/kube-prometheus](https://github.com/prometheus-operator/kube-prometheus) | `54a465834112664de359c82a1c5d117a580dc97e` | Apache-2.0 |
| `raw/falco*.yaml` | [falcosecurity/rules](https://github.com/falcosecurity/rules) | `e7b066bfbc8d81226ca5fa3e95ffd4dee38a2428` | Apache-2.0 |
| `raw/github-advisories.json` | [GitHub Advisory Database](https://github.com/advisories), reviewed advisories published in October and November 2026 | | CC BY 4.0 |
| `synthetic.jsonl` | Written for this project | | |

`training/fetch.py` downloads the files with a commit, and they aren't in the repository.

Changes: the templates in the rules are filled with invented values, and a nature is added.

`raw/advisories.jsonl`, `raw/releases.jsonl` and `raw/incidents.jsonl` come from `training/collect.py`: the
GitHub Advisory Database (CC BY 4.0), the releases of public GitHub repositories, and
[global-cloud-incidents](https://huggingface.co/datasets/WadeHo/global-cloud-incidents) (CC BY 4.0).
`generated.jsonl` was written by the model named in each line.

[RAW.md](RAW.md) lists more sources, for the next training data. No model learned from them yet.
`raw/more-releases.jsonl` is part of them: `training/releases.py` wrote it on 2026-12-28, with the license of each project.
