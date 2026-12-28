# Raw sources

<!-- Written by training/raw.py --page from data/sources.toml: change that file. -->

What the next training data is made from. Nothing here has a label yet. The texts aren't in this
repository: `training/raw.py` downloads them to `data/raw/sources`, always the same version.

```sh
uv run python training/raw.py alerts   # texts like those of an alert, to label
uv run python training/raw.py text     # technical English, only to read
```

Each keeps its license, and its authors are those of the linked project. The classifier is AGPL-3.0,
so sources that forbid commercial use, or have no license, are left out. What today's model learned
from is in [SOURCES.md](SOURCES.md).

## Natures

The labels to train with today, from [LABELING.md](LABELING.md).

| Nature | Labels | Of those, generated |
|---|---|---|
| `outage` | 199 | 47% |
| `degradation` | 782 | 20% |
| `security` | 153 | 80% |
| `vulnerability` | 584 | 25% |
| `update` | 400 | 34% |
| `task` | 242 | 81% |

## Kinds

`training/gather.py` turns these sources into 43,351 alerts, without what repeats. `training/rough.py` counts the kinds
of [KINDS.md](KINDS.md) by typical words. It only shows where texts are missing: it finds the right nature of 57% of the
alerts labeled by hand, and 8,779 texts fit no words. We want at least 500 of each kind, from several sources.

| Kind | Nature | Texts, roughly | Sources | |
|---|---|---|---|---|
| `success` | none | 17 | 6 | **Look for more** |
| `installed` | update | 83 | 8 | **Look for more** |
| `available` | update | 96 | 11 | **Look for more** |
| `action-needed` | task | 126 | 17 | **Look for more** |
| `end-of-support` | update | 163 | 10 | **Look for more** |
| `other` | none | 174 | 5 | **Look for more** |
| `misconfiguration` | vulnerability | 227 | 19 | **Look for more** |
| `redundancy` | degradation | 291 | 20 | **Look for more** |
| `deadline` | task | 308 | 18 | **Look for more** |
| `no-data` | outage | 343 | 24 | **Look for more** |
| `job-failed` | task | 431 | 29 | **Look for more** |
| `deploy-failed` | task | 474 | 25 | **Look for more** |
| `attack` | security | 484 | 12 | **Look for more** |
| `sensitive-change` | security | 1,417 | 9 | Enough |
| `unreachable` | outage | 1,590 | 23 | Enough |
| `capacity` | degradation | 1,692 | 28 | Enough |
| `hardware` | degradation | 1,692 | 19 | Enough |
| `software-flaw` | vulnerability | 2,106 | 4 | Enough |
| `down` | outage | 3,190 | 28 | Enough |
| `intrusion` | security | 4,414 | 13 | Enough |
| `slow` | degradation | 5,251 | 32 | Enough |
| `errors` | degradation | 10,003 | 31 | Enough |

The releases are in [raw/more-releases.jsonl](raw/more-releases.jsonl), because their list changes every day.
`training/releases.py` collects them.

## Prometheus rules

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [kubernetes-sigs/kubernetes-mixin](https://github.com/kubernetes-sigs/kubernetes-mixin) | Kubernetes | Apache-2.0 | [`1fa0a469b5`](https://github.com/kubernetes-sigs/kubernetes-mixin/tree/1fa0a469b5a48bc15832020af3adfde6c42f8b77) | 10 | 80 KB |
| [prometheus/prometheus](https://github.com/prometheus/prometheus) | Prometheus itself | Apache-2.0 | [`af9983c9b6`](https://github.com/prometheus/prometheus/tree/af9983c9b63dba93ac6ae78f1bc2b806bce8aec5) | 10 | 70 KB |
| [prometheus/mysqld_exporter](https://github.com/prometheus/mysqld_exporter) | MySQL | Apache-2.0 | [`bf6175f30f`](https://github.com/prometheus/mysqld_exporter/tree/bf6175f30f44b8043c3cb8d71c63f8758768c7da) | 8 | 108 KB |
| [prometheus-community/postgres_exporter](https://github.com/prometheus-community/postgres_exporter) | PostgreSQL | Apache-2.0 | [`e4aa4b7cb1`](https://github.com/prometheus-community/postgres_exporter/tree/e4aa4b7cb125a12eb6db24ba51f50a49adf2c2ea) | 11 | 51 KB |
| [prometheus-community/windows_exporter](https://github.com/prometheus-community/windows_exporter) | Windows: the rules are in the pages of its documentation | MIT | [`a6f278ed33`](https://github.com/prometheus-community/windows_exporter/tree/a6f278ed33942b90b299126d3390ac5adc9627f6) | 58 | 714 KB |
| [monitoring-mixins/website](https://github.com/monitoring-mixins/website) | Rules of about 80 products, from their own projects | Apache-2.0 | [`6b293a37da`](https://github.com/monitoring-mixins/website/tree/6b293a37da97fb814307323c4ba92da303eb9955) | 106 | 490 KB |
| [grafana/jsonnet-libs](https://github.com/grafana/jsonnet-libs) | Databases, queues, network and storage | Apache-2.0 | [`35339732aa`](https://github.com/grafana/jsonnet-libs/tree/35339732aa75b490aadccd62eaa1fdcdffad31f7) | 168 | 656 KB |
| [grafana/mimir](https://github.com/grafana/mimir) | Mimir | AGPL-3.0 | [`51a27f6d15`](https://github.com/grafana/mimir/tree/51a27f6d15a213283f9e21d663500c69d6a82f27) | 1 | 109 KB |
| [grafana/tempo](https://github.com/grafana/tempo) | Tempo | AGPL-3.0 | [`97820b5198`](https://github.com/grafana/tempo/tree/97820b5198e0a016ca9e56b89ea8e8f3bde9a1a9) | 1 | 20 KB |
| [rook/rook](https://github.com/rook/rook) | Ceph | Apache-2.0 | [`70af48482a`](https://github.com/rook/rook/tree/70af48482a352d9891f64fa1dc79c49120da7f61) | 2 | 64 KB |
| [cloudnative-pg/cloudnative-pg](https://github.com/cloudnative-pg/cloudnative-pg) | PostgreSQL in Kubernetes | Apache-2.0 | [`2a11e517e4`](https://github.com/cloudnative-pg/cloudnative-pg/tree/2a11e517e49d608d1ce8c07e34deef5990086b9e) | 4 | 7 KB |
| [strimzi/strimzi-kafka-operator](https://github.com/strimzi/strimzi-kafka-operator) | Kafka | Apache-2.0 | [`c1a8b31bee`](https://github.com/strimzi/strimzi-kafka-operator/tree/c1a8b31beeb25be98d0ba81d98442132917e327e) | 48 | 954 KB |
| [VictoriaMetrics/VictoriaMetrics](https://github.com/VictoriaMetrics/VictoriaMetrics) | VictoriaMetrics | Apache-2.0 | [`dc941f10a3`](https://github.com/VictoriaMetrics/VictoriaMetrics/tree/dc941f10a3c03c11f20aad378fb9d73b340ee0a9) | 9 | 90 KB |
| [pingcap/tidb](https://github.com/pingcap/tidb) | TiDB | Apache-2.0 | [`0a1dcb4f6b`](https://github.com/pingcap/tidb/tree/0a1dcb4f6b886d7b3327a119eff2cfbbc33d465d) | 2 | 8 KB |
| [scylladb/scylla-monitoring](https://github.com/scylladb/scylla-monitoring) | ScyllaDB | Apache-2.0 | [`03abfbc7a7`](https://github.com/scylladb/scylla-monitoring/tree/03abfbc7a77a182b83c670a2af2f779d5a554926) | 6 | 152 KB |
| [gardener/gardener](https://github.com/gardener/gardener) | Clusters of Gardener | Apache-2.0 | [`95e5642815`](https://github.com/gardener/gardener/tree/95e564281596017cf44aab9e499e52ecb8c9bfa0) | 120 | 6 MB |
| [sapcc/helm-charts](https://github.com/sapcc/helm-charts) | OpenStack, databases, network and backups of SAP's cloud | Apache-2.0 | [`176888d40e`](https://github.com/sapcc/helm-charts/tree/176888d40ea34675757d0e6595ba7715288f7df5) | 270 | 1 MB |
| [giantswarm/prometheus-rules](https://github.com/giantswarm/prometheus-rules) | Clusters of Giant Swarm | Apache-2.0 | [`d772727edc`](https://github.com/giantswarm/prometheus-rules/tree/d772727edc060188fc630b8690abc4510b14adfd) | 128 | 636 KB |
| [cloudfoundry/prometheus-boshrelease](https://github.com/cloudfoundry/prometheus-boshrelease) | Cloud Foundry, BOSH and databases | Apache-2.0 | [`50b487b4c6`](https://github.com/cloudfoundry/prometheus-boshrelease/tree/50b487b4c6bd4d0994b32614789c4f2c4c5857b5) | 49 | 177 KB |
| [openstack/openstack-helm](https://github.com/openstack/openstack-helm) | OpenStack | Apache-2.0 | [`4458de7c4e`](https://github.com/openstack/openstack-helm/tree/4458de7c4ee769e508ca2ab97256da59cfa3dbf6) | 15 | 78 KB |
| [wikimedia/operations-alerts](https://github.com/wikimedia/operations-alerts) | What Wikimedia's teams are told about its servers | Apache-2.0 | [`a47ff9b96e`](https://github.com/wikimedia/operations-alerts/tree/a47ff9b96ed769aa18c9c5d1ee6ef12288adbb0b) | 223 | 636 KB |

## Alerts of other tools

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [netdata/netdata](https://github.com/netdata/netdata) | Netdata: servers, disks, databases | GPL-3.0 | [`707338ce7b`](https://github.com/netdata/netdata/tree/707338ce7b1a02d161e01c0da9bead3e1f159692) | 146 | 743 KB |
| [zabbix/community-templates](https://github.com/zabbix/community-templates) | Zabbix triggers: servers, network, hardware, backups. Many repeat, and not all are in English | MIT | [`54bbc2a4d2`](https://github.com/zabbix/community-templates/tree/54bbc2a4d2bffee5b5244d4bde38658b371cca22) | 2,035 | 62 MB |
| [Azure/azure-monitor-baseline-alerts](https://github.com/Azure/azure-monitor-baseline-alerts) | Services of Azure | MIT | [`3c1180e84e`](https://github.com/Azure/azure-monitor-baseline-alerts/tree/3c1180e84e0456ae5174a1147e4422c5502964e6) | 78 | 531 KB |
| [DataDog/integrations-core](https://github.com/DataDog/integrations-core) | Recommended monitors of Datadog | BSD-3-Clause | [`d509c7a653`](https://github.com/DataDog/integrations-core/tree/d509c7a65391fc73efbb7f35e72384865bebff3f) | 395 | 634 KB |
| [newrelic/newrelic-quickstarts](https://github.com/newrelic/newrelic-quickstarts) | Recommended alerts of New Relic | Apache-2.0 | [`eaa51b7532`](https://github.com/newrelic/newrelic-quickstarts/tree/eaa51b753299bd901f3742e8f2b699bf7822bdd5) | 1,024 | 1 MB |

## Security detections

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [Azure/Azure-Sentinel](https://github.com/Azure/Azure-Sentinel) | Microsoft Sentinel | MIT | [`88d56fb0c0`](https://github.com/Azure/Azure-Sentinel/tree/88d56fb0c0f433b949809641be2a02ca253231d0) | 3,862 | 13 MB |
| [splunk/security_content](https://github.com/splunk/security_content) | Splunk | Apache-2.0 | [`f6a6e4210c`](https://github.com/splunk/security_content/tree/f6a6e4210c8d88053c8a3d9c0fcadb25db1213ba) | 2,268 | 10 MB |
| [panther-labs/panther-analysis](https://github.com/panther-labs/panther-analysis) | Panther | Apache-2.0 | [`18dd7fcd82`](https://github.com/panther-labs/panther-analysis/tree/18dd7fcd821a5f3547f4ac9358e29e9142437f11) | 877 | 4 MB |
| [crowdsecurity/hub](https://github.com/crowdsecurity/hub) | CrowdSec: attacks on web servers and SSH | MIT | [`a84cc3d901`](https://github.com/crowdsecurity/hub/tree/a84cc3d9012d412f48597a670f3735f1e151984e) | 804 | 1 MB |
| [chainguard-dev/osquery-defense-kit](https://github.com/chainguard-dev/osquery-defense-kit) | osquery | Apache-2.0 | [`7993e824af`](https://github.com/chainguard-dev/osquery-defense-kit/tree/7993e824afd068b0f936b6ab820de532782dab2f) | 163 | 739 KB |

## Documentation

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [prometheus-operator/runbooks](https://github.com/prometheus-operator/runbooks) | What the alerts of Kubernetes mean and what to do | Apache-2.0 | [`a685d14cf5`](https://github.com/prometheus-operator/runbooks/tree/a685d14cf5128bb30e2bf935c3983decd772d885) | 118 | 112 KB |
| [openshift/runbooks](https://github.com/openshift/runbooks) | The same for OpenShift | Apache-2.0 | [`dbe71e8ede`](https://github.com/openshift/runbooks/tree/dbe71e8ede3341f9db8714a91b4e6a04d587b527) | 344 | 2 MB |
| [kubevirt/monitoring](https://github.com/kubevirt/monitoring) | The same for virtual machines in Kubernetes | Apache-2.0 | [`9ae5f4cdaf`](https://github.com/kubevirt/monitoring/tree/9ae5f4cdaf777c4436c5ff1ede4c4ee6b1d8741e) | 89 | 255 KB |
| [kubernetes/website](https://github.com/kubernetes/website) | Documentation of Kubernetes | CC-BY-4.0 | [`9a877df69b`](https://github.com/kubernetes/website/tree/9a877df69b081db8d150fc81ac0a9447620ee7ae) | 1,860 | 18 MB |

## Backups, jobs and deployments

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [borgmatic-collective/borgmatic](https://github.com/borgmatic-collective/borgmatic) | Backups with borgmatic: its messages, in the code | GPL-3.0 | [`a218e95a56`](https://github.com/borgmatic-collective/borgmatic/tree/a218e95a565e16dfb7725020c2698ac1d1b90bbc) | 41 | 113 KB |
| [borgbackup/borg](https://github.com/borgbackup/borg) | Backups with Borg: its errors, in the code | BSD-3-Clause | [`16a9a2536b`](https://github.com/borgbackup/borg/tree/16a9a2536b797b006bd49a97b34284f58ee7522f) | 54 | 914 KB |
| [restic/restic](https://github.com/restic/restic) | Backups with restic: its messages, in the code | BSD-2-Clause | [`eba42dac70`](https://github.com/restic/restic/tree/eba42dac704a9731a134ac915a2b21b7bfb8faae) | 124 | 603 KB |
| [kopia/kopia](https://github.com/kopia/kopia) | Backups with Kopia: what it sends | Apache-2.0 | [`37f2f39f64`](https://github.com/kopia/kopia/tree/37f2f39f64b4bee057ae712874c8102da949ba48) | 20 | 33 KB |
| [proxmox/proxmox-backup](https://github.com/proxmox/proxmox-backup) | Proxmox Backup: what it sends about backups, copies and updates | AGPL-3.0 | [`4940514b0f`](https://github.com/proxmox/proxmox-backup/tree/4940514b0f05d6cd6a5f711edfdd47c1fa41b537) | 28 | 5 KB |
| [proxmox/pve-manager](https://github.com/proxmox/pve-manager) | Proxmox VE: what it sends about backups, replication and updates | AGPL-3.0 | [`ca3bcb0f76`](https://github.com/proxmox/pve-manager/tree/ca3bcb0f76d464d365294baa4e571388a6f21912) | 11 | 52 KB |
| [truenas/middleware](https://github.com/truenas/middleware) | TrueNAS: its alerts about disks, copies, jobs and updates | LGPL-3.0 | [`17d3ba00b6`](https://github.com/truenas/middleware/tree/17d3ba00b696900d17f0f18fc765a9843f5e0656) | 72 | 216 KB |
| [EnterpriseDB/barman](https://github.com/EnterpriseDB/barman) | Backups of PostgreSQL with Barman: its messages, in the code | GPL-3.0 | [`ee8e319f1d`](https://github.com/EnterpriseDB/barman/tree/ee8e319f1d35450e5bcb02de8f230012dd8baadf) | 30 | 2 MB |
| [jimsalterjrs/sanoid](https://github.com/jimsalterjrs/sanoid) | Snapshots and copies of ZFS: its messages, in the code | GPL-3.0 | [`d39b51a013`](https://github.com/jimsalterjrs/sanoid/tree/d39b51a013081e86bb26a6859866c34d98c39ea3) | 2 | 149 KB |
| [rsnapshot/rsnapshot](https://github.com/rsnapshot/rsnapshot) | Backups with rsnapshot: its messages, in the code | GPL-2.0-or-later | [`7b6b084a3c`](https://github.com/rsnapshot/rsnapshot/tree/7b6b084a3cb154fb2e454b70fdb66b955ca91308) | 1 | 221 KB |
| [healthchecks/healthchecks](https://github.com/healthchecks/healthchecks) | Jobs that didn't report: what Healthchecks sends | BSD-3-Clause | [`5be35706cf`](https://github.com/healthchecks/healthchecks/tree/5be35706cf0a054fab1aff4d52ec3aa1e9a97ebc) | 94 | 165 KB |
| [jhuckaby/Cronicle](https://github.com/jhuckaby/Cronicle) | Scheduled jobs: what Cronicle sends | MIT | [`e47e3dbbce`](https://github.com/jhuckaby/Cronicle/tree/e47e3dbbce82a87b4682e4dd7a81a6409dc3e30c) | 6 | 3 KB |
| [systemd/systemd](https://github.com/systemd/systemd) | What systemd writes about services and jobs | LGPL-2.1-or-later | [`117027911e`](https://github.com/systemd/systemd/tree/117027911e0723a497885b6709775247357a206c) | 1 | 40 KB |
| [argoproj/argo-cd](https://github.com/argoproj/argo-cd) | Deployments: what Argo CD sends | Apache-2.0 | [`afca940b99`](https://github.com/argoproj/argo-cd/tree/afca940b99eef84f44618ef3f57b50320ae827da) | 8 | 18 KB |

## Updates

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [crazy-max/diun](https://github.com/crazy-max/diun) | New container images: what Diun sends | MIT | [`585c88dfb7`](https://github.com/crazy-max/diun/tree/585c88dfb72881550669cc9629e66d447d151f42) | 39 | 105 KB |
| [containrrr/watchtower](https://github.com/containrrr/watchtower) | Updated containers: what Watchtower sends | Apache-2.0 | [`ca0e86e824`](https://github.com/containrrr/watchtower/tree/ca0e86e824ec05389ab972ea97d04d4bf0476e90) | 21 | 79 KB |
| [mvo5/unattended-upgrades](https://github.com/mvo5/unattended-upgrades) | Updates of Debian and Ubuntu: its messages, in the code | GPL-2.0-or-later | [`7ad40e4d10`](https://github.com/mvo5/unattended-upgrades/tree/7ad40e4d1007aae7b18f2d934886221677415362) | 1 | 137 KB |
| [home-assistant/core](https://github.com/home-assistant/core) | Home Assistant: what its integrations ask to repair or update, among other texts | Apache-2.0 | [`1fe679f4b5`](https://github.com/home-assistant/core/tree/1fe679f4b5221e52253fedf700e4737c778b0b15) | 1,186 | 6 MB |

## Messages about attacks

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [fail2ban/fail2ban](https://github.com/fail2ban/fail2ban) | What fail2ban sends, and log lines of attacks on 80 services | GPL-2.0-or-later | [`749cbebceb`](https://github.com/fail2ban/fail2ban/tree/749cbebcebb42457b0049b528e27721b779d70ac) | 118 | 347 KB |
| [crowdsecurity/crowdsec](https://github.com/crowdsecurity/crowdsec) | What CrowdSec sends | MIT | [`812f8b1023`](https://github.com/crowdsecurity/crowdsec/tree/812f8b102336812ee8540c1ca3276c6bf40aca00) | 7 | 8 KB |

## Incidents

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [status-pages](https://huggingface.co/datasets/APProjects/saas-vendor-status-pages-outages-incidents-daily) | Incidents of the status pages of about 1,100 companies, in the companies' own words | CC-BY-4.0 | e811a89b68 | 1 | 4 MB |
| [world-outages-ledger](https://huggingface.co/datasets/Lilambd/world-outages-ledger) | Incidents of cloud providers since 2019, with their impact | CC-BY-4.0 | db7733ccc2 | 1 | 679 KB |
| [cloud-incident-reports](https://zenodo.org/records/14010282) | Reports of incidents of AWS, Azure and Google Cloud, 2016 to 2024 | CC-BY-4.0 | v1 | 1 | 6 MB |

## Vulnerabilities

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [cve](https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025) | Descriptions of 280,694 vulnerabilities, 1999 to 2025. Only a few thousand are needed | CC0-1.0 | f19a95aa84 | 1 | 103 MB |

## Technical texts

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [github-issues](https://huggingface.co/datasets/common-pile/github_archive_filtered) | Issues and discussions of openly licensed projects of GitHub, by Common Pile: 1 of its 19 files | One for each text | 52282fe966 | 1 | 810 MB |
| [syslog](https://huggingface.co/datasets/witfoo/syslog-to-artifact) | Log lines of real systems, with invented names and addresses according to WitFoo | Apache-2.0 | 64ba7aef1e | 1 | 33 MB |
| [apache-bugs](https://huggingface.co/datasets/Partha117/apache_bug_reports) | 22,747 bug reports of Apache and Eclipse projects | Apache-2.0 | 88a642757c | 1 | 10 MB |

## Add one

1. Read its license, and check that it allows any use.
2. Add it to `data/sources.toml`, with a commit or the checksum of each file.
3. Run `raw.py all`, `gather.py`, `rough.py` and `raw.py all --page` of `training/`, in this order. It stops if the license of a repository isn't the one you wrote.
