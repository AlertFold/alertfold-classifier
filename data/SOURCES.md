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

## For the next training data

No model learned from these yet. [RAW.md](RAW.md) lists every source, with its license and version.
Most of their texts aren't in the repository. These are:

| Files | From | License |
|---|---|---|
| `raw/more-releases.jsonl` | Names and versions of releases on GitHub, by `training/releases.py` on 2026-12-28 | In each line |
| `raw/release-notes.jsonl` | The first words of the notes of releases on GitHub, by `training/release_notes.py` on 2026-12-29 | In each line |
| `formats.toml` | Messages copied from the code of the tool that each one names | That of the tool, in [RAW.md](RAW.md) |
| `written.toml` | Written for this project | AGPL-3.0 |

## Only to test

No model may learn from these.

| Files | From | License |
|---|---|---|
| `heldout.jsonl` | The sources "only to test" of [RAW.md](RAW.md#only-to-test), Emerging Threats, and the releases of those tools and of one in ten projects | In each line |
| `heldout.toml` | Messages copied from the code of the tool that each one names | That of the tool, in [RAW.md](RAW.md#only-to-test) |
| `raw/emerging-threats.jsonl` | [Emerging Threats Open](https://rules.emergingthreats.net/open/), only the names of its own rules | [BSD-3-Clause](raw/emerging-threats.LICENSE) |

Changes: what is different each time is filled with invented values. `training/heldout.py` turns the
categories of the authors into our natures and kinds.
