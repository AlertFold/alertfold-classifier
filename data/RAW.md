# Raw sources

<!-- Written by training/raw.py --page from data/sources.toml: change that file. -->

What the next training data is made from. Nothing here has a label yet, except what is
[only to test](#only-to-test): no model learns from that. The texts aren't in this repository: `training/raw.py` downloads them to `data/raw/sources`, always the same version.

```sh
uv run python training/raw.py alerts   # texts like those of an alert, to label
uv run python training/raw.py text     # technical English, only to read
uv run python training/raw.py test     # labeled by other people, only to test a model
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

`training/gather.py` turns these sources into 61,479 alerts, without what repeats. With them and the 428 messages below, `training/rough.py` counts the kinds
of [KINDS.md](KINDS.md) by typical words. It only shows where texts are missing: it finds the right nature of 58% of the
alerts labeled by hand, and 10,402 texts fit no words. We want about 800 different ones of each kind, from several sources.

[formats.toml](formats.toml) has 428 messages. Tools really send them, and their text is copied from the code of each one, except
for 8 sentences of ours about the end of support. `training/formats.py` fills them with invented names. Only the products, versions and dates of the end of support are real. Each message counts as one text, and its other
3,876 variations apart, because they say almost the same. 275 of them fit no words. They must never be used to test a model.

Real texts of 3 kinds are hard to find. For those, [written.toml](written.toml) has things and sentences that we wrote, and `training/written.py` joins them
into 775 alerts. They teach less than real ones: many share a sentence or a thing. They are marked with `written` and must never be used to test a model either.

| Kind | Nature | Texts, roughly | Written by us | Variations | Sources | |
|---|---|---|---|---|---|---|
| `deadline` | task | 545 | 300 | 381 | 74 | Enough with ours |
| `no-data` | outage | 603 | 215 | 45 | 65 | Enough with ours |
| `redundancy` | degradation | 648 | 260 | 157 | 74 | Enough with ours |
| `deploy-failed` | task | 799 |  | 221 | 82 | **Look for more** |
| `attack` | security | 948 |  | 95 | 22 | Enough |
| `job-failed` | task | 966 |  | 411 | 81 | Enough |
| `success` | none | 994 |  | 502 | 72 | Enough |
| `other` | none | 1,030 |  | 128 | 35 | Enough |
| `unreachable` | outage | 1,244 |  | 5 | 48 | Enough |
| `end-of-support` | update | 1,265 |  | 439 | 51 | Enough |
| `action-needed` | task | 1,336 |  | 101 | 83 | Enough |
| `sensitive-change` | security | 1,438 |  | 33 | 12 | Enough |
| `available` | update | 1,708 |  | 325 | 53 | Enough |
| `hardware` | degradation | 1,901 |  | 8 | 38 | Enough |
| `software-flaw` | vulnerability | 2,112 |  | 0 | 9 | Enough |
| `capacity` | degradation | 2,469 |  | 65 | 96 | Enough |
| `installed` | update | 2,722 |  | 302 | 62 | Enough |
| `down` | outage | 3,476 |  | 86 | 106 | Enough |
| `misconfiguration` | vulnerability | 3,704 |  | 7 | 39 | Enough |
| `intrusion` | security | 4,538 |  | 0 | 20 | Enough |
| `slow` | degradation | 5,314 |  | 57 | 93 | Enough |
| `errors` | degradation | 11,745 |  | 233 | 128 | Enough |

The releases are in [raw/more-releases.jsonl](raw/more-releases.jsonl), because their list changes every day.
`training/releases.py` collects them. `training/release_notes.py` collects the first words of the notes of up to three
releases of each project, in [raw/release-notes.jsonl](raw/release-notes.jsonl), with the license of each one.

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
| [cloudnative-pg/cloudnative-pg](https://github.com/cloudnative-pg/cloudnative-pg) | PostgreSQL in Kubernetes | Apache-2.0 | [`2a11e517e4`](https://github.com/cloudnative-pg/cloudnative-pg/tree/2a11e517e49d608d1ce8c07e34deef5990086b9e) | 852 | 6 MB |
| [strimzi/strimzi-kafka-operator](https://github.com/strimzi/strimzi-kafka-operator) | Kafka: its rules, and what its operator warns about | Apache-2.0 | [`c1a8b31bee`](https://github.com/strimzi/strimzi-kafka-operator/tree/c1a8b31beeb25be98d0ba81d98442132917e327e) | 246 | 3 MB |
| [VictoriaMetrics/VictoriaMetrics](https://github.com/VictoriaMetrics/VictoriaMetrics) | VictoriaMetrics | Apache-2.0 | [`dc941f10a3`](https://github.com/VictoriaMetrics/VictoriaMetrics/tree/dc941f10a3c03c11f20aad378fb9d73b340ee0a9) | 9 | 90 KB |
| [pingcap/tidb](https://github.com/pingcap/tidb) | TiDB | Apache-2.0 | [`0a1dcb4f6b`](https://github.com/pingcap/tidb/tree/0a1dcb4f6b886d7b3327a119eff2cfbbc33d465d) | 2 | 8 KB |
| [scylladb/scylla-monitoring](https://github.com/scylladb/scylla-monitoring) | ScyllaDB | Apache-2.0 | [`03abfbc7a7`](https://github.com/scylladb/scylla-monitoring/tree/03abfbc7a77a182b83c670a2af2f779d5a554926) | 6 | 152 KB |
| [gardener/gardener](https://github.com/gardener/gardener) | Clusters of Gardener | Apache-2.0 | [`95e5642815`](https://github.com/gardener/gardener/tree/95e564281596017cf44aab9e499e52ecb8c9bfa0) | 120 | 6 MB |
| [sapcc/helm-charts](https://github.com/sapcc/helm-charts) | OpenStack, databases, network and backups of SAP's cloud | Apache-2.0 | [`176888d40e`](https://github.com/sapcc/helm-charts/tree/176888d40ea34675757d0e6595ba7715288f7df5) | 270 | 1 MB |
| [giantswarm/prometheus-rules](https://github.com/giantswarm/prometheus-rules) | Clusters of Giant Swarm | Apache-2.0 | [`d772727edc`](https://github.com/giantswarm/prometheus-rules/tree/d772727edc060188fc630b8690abc4510b14adfd) | 128 | 636 KB |
| [cloudfoundry/prometheus-boshrelease](https://github.com/cloudfoundry/prometheus-boshrelease) | Cloud Foundry, BOSH and databases | Apache-2.0 | [`50b487b4c6`](https://github.com/cloudfoundry/prometheus-boshrelease/tree/50b487b4c6bd4d0994b32614789c4f2c4c5857b5) | 49 | 177 KB |
| [openstack/openstack-helm](https://github.com/openstack/openstack-helm) | OpenStack | Apache-2.0 | [`4458de7c4e`](https://github.com/openstack/openstack-helm/tree/4458de7c4ee769e508ca2ab97256da59cfa3dbf6) | 15 | 78 KB |
| [wikimedia/operations-alerts](https://github.com/wikimedia/operations-alerts) | What Wikimedia's teams are told about its servers | Apache-2.0 | [`a47ff9b96e`](https://github.com/wikimedia/operations-alerts/tree/a47ff9b96ed769aa18c9c5d1ee6ef12288adbb0b) | 223 | 636 KB |
| [truvity/nats](https://github.com/truvity/nats) | NATS and JetStream | MIT | [`32888ae457`](https://github.com/truvity/nats/tree/32888ae457b85ab0cde51cdc0bbb0410d93630e7) | 1 | 16 KB |
| [pgsty/pigsty](https://github.com/pgsty/pigsty) | PostgreSQL, etcd, Kafka, Redis, MinIO and servers | Apache-2.0 | [`877a2a7c42`](https://github.com/pgsty/pigsty/tree/877a2a7c429bbea745e3f41194930d02fb657fd4) | 9 | 184 KB |
| [cozystack/cozystack](https://github.com/cozystack/cozystack) | etcd, Kafka, PostgreSQL and clusters | Apache-2.0 | [`864df05fb8`](https://github.com/cozystack/cozystack/tree/864df05fb8786b2c07d15563d8da6af9479c2b4a) | 43 | 193 KB |
| [AutoMQ/automq](https://github.com/AutoMQ/automq) | Kafka | Apache-2.0 | [`93b9ed8383`](https://github.com/AutoMQ/automq/tree/93b9ed8383e4480b32f245ac666618d840e80289) | 2 | 29 KB |
| [redpanda-data/observability](https://github.com/redpanda-data/observability) | Redpanda, which speaks like Kafka | Apache-2.0 | [`a893cc87dc`](https://github.com/redpanda-data/observability/tree/a893cc87dc4f0d4e2a0231912542d724c7314d93) | 2 | 22 KB |
| [confluentinc/jmx-monitoring-stacks](https://github.com/confluentinc/jmx-monitoring-stacks) | Kafka, Kafka Connect and ZooKeeper | Apache-2.0 | [`f376263fc6`](https://github.com/confluentinc/jmx-monitoring-stacks/tree/f376263fc6d7270185ab6abab9a8c379079e2a92) | 6 | 9 KB |
| [Altinity/clickhouse-operator](https://github.com/Altinity/clickhouse-operator) | ClickHouse, its Keeper, ZooKeeper and backups | Apache-2.0 | [`9fda0d6637`](https://github.com/Altinity/clickhouse-operator/tree/9fda0d663734dcfdde4f51a841ece404047a590e) | 4 | 112 KB |
| [percona/pmm](https://github.com/percona/pmm) | MySQL, MongoDB, PostgreSQL, ProxySQL, Valkey and Redis | AGPL-3.0 | [`64d332f382`](https://github.com/percona/pmm/tree/64d332f38271383f552155f2acc0b4a606d9c3b2) | 54 | 56 KB |
| [red-hat-storage/ocs-operator](https://github.com/red-hat-storage/ocs-operator) | Storage of OpenShift | Apache-2.0 | [`bf27001676`](https://github.com/red-hat-storage/ocs-operator/tree/bf27001676d24b17f135ed902e88a1aae7ea46b8) | 2 | 63 KB |
| [piraeusdatastore/piraeus-operator](https://github.com/piraeusdatastore/piraeus-operator) | Replicated disks of DRBD and LINSTOR | Apache-2.0 | [`cd8f0676b8`](https://github.com/piraeusdatastore/piraeus-operator/tree/cd8f0676b897ef290d1e8b099b4c063f2839733b) | 1 | 5 KB |
| [canonical/hardware-observer-operator](https://github.com/canonical/hardware-observer-operator) | RAID controllers, disks, sensors and GPUs of servers | Apache-2.0 | [`ebe49cab59`](https://github.com/canonical/hardware-observer-operator/tree/ebe49cab59a1b1fed7835840c55a4232b32b4e6f) | 11 | 32 KB |
| [Obmondo/KubeAid](https://github.com/Obmondo/KubeAid) | Linux servers: disks, RAID, ZFS, mail, DNS, backups and updates | AGPL-3.0 | [`01b5955298`](https://github.com/Obmondo/KubeAid/tree/01b595529829f5a91c9875420d01732d75920f42) | 33 | 72 KB |
| [DrDroidLab/prometheus-alert-templates](https://github.com/DrDroidLab/prometheus-alert-templates) | Databases, queues and Kubernetes | MIT | [`029573c4dc`](https://github.com/DrDroidLab/prometheus-alert-templates/tree/029573c4dc3034f14f99dd125dadb2d6a3582913) | 13 | 51 KB |
| [GoogleCloudPlatform/prometheus-engine](https://github.com/GoogleCloudPlatform/prometheus-engine) | Databases, proxies and other servers | Apache-2.0 | [`aadf8fb3a8`](https://github.com/GoogleCloudPlatform/prometheus-engine/tree/aadf8fb3a83b9fc96ebcfe0d1e063e252cd5c073) | 32 | 76 KB |
| [3scale-sre/prometheus-exporter-operator](https://github.com/3scale-sre/prometheus-exporter-operator) | Databases, web checks and services of AWS | Apache-2.0 | [`cfcdbec674`](https://github.com/3scale-sre/prometheus-exporter-operator/tree/cfcdbec6747269fb524a37e0f281075da7002c5f) | 11 | 18 KB |
| [dcos/prometheus-alert-rules](https://github.com/dcos/prometheus-alert-rules) | Cassandra, Elasticsearch, Kafka and storage | Apache-2.0 | [`3e597c4c14`](https://github.com/dcos/prometheus-alert-rules/tree/3e597c4c146ab08c6f257aaeada12e9aae482358) | 5 | 23 KB |
| [pluralsh/plural-artifacts](https://github.com/pluralsh/plural-artifacts) | Kafka, MongoDB, Redis, InfluxDB and MySQL | Apache-2.0 | [`6c1ea2f7fb`](https://github.com/pluralsh/plural-artifacts/tree/6c1ea2f7fb2099b03ce820a6c34fed2f7446ecc7) | 5 | 20 KB |
| [autobase-tech/autobase](https://github.com/autobase-tech/autobase) | PostgreSQL with Patroni, pgBackRest and etcd | MIT | [`acd4808574`](https://github.com/autobase-tech/autobase/tree/acd480857479e04087fbce5c2b0850766dd77701) | 1 | 22 KB |
| [canonical/postgresql-operator](https://github.com/canonical/postgresql-operator) | Patroni, pgBackRest and PgBouncer | Apache-2.0 | [`9a3f13ad6e`](https://github.com/canonical/postgresql-operator/tree/9a3f13ad6ee264e2b8de54e7b8dc7592d404a703) | 3 | 6 KB |
| [rabbitmq/cluster-operator](https://github.com/rabbitmq/cluster-operator) | RabbitMQ | MPL-2.0 | [`673b6ee2a5`](https://github.com/rabbitmq/cluster-operator/tree/673b6ee2a5d958cae833db74e574489874ffb16f) | 13 | 22 KB |
| [totvslabs/couchbase-exporter](https://github.com/totvslabs/couchbase-exporter) | Couchbase | MIT | [`85b6cee2aa`](https://github.com/totvslabs/couchbase-exporter/tree/85b6cee2aa3754530533f8eb36c218d80aea362e) | 1 | 5 KB |
| [openshift/elasticsearch-operator](https://github.com/openshift/elasticsearch-operator) | Elasticsearch | Apache-2.0 | [`81cd6e70c1`](https://github.com/openshift/elasticsearch-operator/tree/81cd6e70c15eea7c947e5f2aee3a9a2ba3b0806e) | 1 | 10 KB |
| [apache/solr](https://github.com/apache/solr) | Solr | Apache-2.0 | [`ac63fa007d`](https://github.com/apache/solr/tree/ac63fa007d3726dc782e42fa8bdd53853074f292) | 1 | 13 KB |
| [VictoriaMetrics/VictoriaLogs](https://github.com/VictoriaMetrics/VictoriaLogs) | VictoriaLogs and what collects its logs | Apache-2.0 | [`b1d78c266e`](https://github.com/VictoriaMetrics/VictoriaLogs/tree/b1d78c266e169d14ffde702586793e9ccc5ab90b) | 3 | 17 KB |
| [metallb/metallb](https://github.com/metallb/metallb) | Addresses that MetalLB gives | Apache-2.0 | [`ef9ab5d843`](https://github.com/metallb/metallb/tree/ef9ab5d843dacd7368f1b62e0c8a62547e815e91) | 1 | 4 KB |
| [openshift/cluster-monitoring-operator](https://github.com/openshift/cluster-monitoring-operator) | Clusters of OpenShift | Apache-2.0 | [`6471cbc3b1`](https://github.com/openshift/cluster-monitoring-operator/tree/6471cbc3b19a2544940628dd31a21eb7c75ba7af) | 13 | 135 KB |
| [openshift/cluster-etcd-operator](https://github.com/openshift/cluster-etcd-operator) | etcd of OpenShift | Apache-2.0 | [`e4a5c63a29`](https://github.com/openshift/cluster-etcd-operator/tree/e4a5c63a29e84fc834334f58dba39ad73cf30acc) | 3 | 58 KB |
| [openshift/machine-config-operator](https://github.com/openshift/machine-config-operator) | Servers of OpenShift | Apache-2.0 | [`8dbf77f501`](https://github.com/openshift/machine-config-operator/tree/8dbf77f501c8cff75c94170c84266d956c8f5ec0) | 1 | 13 KB |
| [openshift/cluster-storage-operator](https://github.com/openshift/cluster-storage-operator) | Volumes of vSphere and OpenShift | Apache-2.0 | [`046eb99957`](https://github.com/openshift/cluster-storage-operator/tree/046eb99957960ef1ce8815917796f8f41d5908b4) | 4 | 36 KB |
| [openshift/cluster-ingress-operator](https://github.com/openshift/cluster-ingress-operator) | HAProxy and names of OpenShift | Apache-2.0 | [`ef284f738f`](https://github.com/openshift/cluster-ingress-operator/tree/ef284f738fe2b430cf693f02743fffc98621ca67) | 1 | 9 KB |
| [NetApp/harvest](https://github.com/NetApp/harvest) | Storage of NetApp: disks, copies, failovers and licenses | Apache-2.0 | [`74226b5c07`](https://github.com/NetApp/harvest/tree/74226b5c07cce1682d79b58b64613af3eb8a166c) | 3 | 171 KB |

## Alerts of other tools

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [nats-io/nats-server](https://github.com/nats-io/nats-server) | What NATS warns about in its log | Apache-2.0 | [`1644187440`](https://github.com/nats-io/nats-server/tree/164418744058e704ded16bd015c6804e6c06b5c0) | 144 | 14 MB |
| [nats-io/jsm.go](https://github.com/nats-io/jsm.go) | Notices of JetStream, and what `nats server check` finds | Apache-2.0 | [`4603604f5d`](https://github.com/nats-io/jsm.go/tree/4603604f5d72929f8d591d2966a7c377356e3fca) | 50 | 268 KB |
| [etcd-io/etcd](https://github.com/etcd-io/etcd) | What etcd warns about in its log | Apache-2.0 | [`ebc79446e2`](https://github.com/etcd-io/etcd/tree/ebc79446e22b1771bc940bc5833cb7f5ecf01383) | 309 | 2 MB |
| [netdata/netdata](https://github.com/netdata/netdata) | Netdata: servers, disks, databases | GPL-3.0 | [`707338ce7b`](https://github.com/netdata/netdata/tree/707338ce7b1a02d161e01c0da9bead3e1f159692) | 146 | 743 KB |
| [zabbix/community-templates](https://github.com/zabbix/community-templates) | Zabbix triggers: servers, network, hardware, backups. Many repeat, and not all are in English | MIT | [`54bbc2a4d2`](https://github.com/zabbix/community-templates/tree/54bbc2a4d2bffee5b5244d4bde38658b371cca22) | 2,035 | 62 MB |
| [Azure/azure-monitor-baseline-alerts](https://github.com/Azure/azure-monitor-baseline-alerts) | Services of Azure | MIT | [`3c1180e84e`](https://github.com/Azure/azure-monitor-baseline-alerts/tree/3c1180e84e0456ae5174a1147e4422c5502964e6) | 78 | 531 KB |
| [DataDog/integrations-core](https://github.com/DataDog/integrations-core) | Recommended monitors of Datadog | BSD-3-Clause | [`d509c7a653`](https://github.com/DataDog/integrations-core/tree/d509c7a65391fc73efbb7f35e72384865bebff3f) | 395 | 634 KB |
| [newrelic/newrelic-quickstarts](https://github.com/newrelic/newrelic-quickstarts) | Recommended alerts of New Relic | Apache-2.0 | [`eaa51b7532`](https://github.com/newrelic/newrelic-quickstarts/tree/eaa51b753299bd901f3742e8f2b699bf7822bdd5) | 1,024 | 1 MB |
| [librenms/librenms](https://github.com/librenms/librenms) | Recommended alerts of LibreNMS for network devices, servers and applications | GPL-3.0 | [`f9a3c3eedd`](https://github.com/librenms/librenms/tree/f9a3c3eeddcdcaee922bd83964a8ea1ae0aaf75a) | 1 | 129 KB |
| [louislam/uptime-kuma](https://github.com/louislam/uptime-kuma) | Websites that are down or back, and their certificates and domains | MIT | [`45eaf9d338`](https://github.com/louislam/uptime-kuma/tree/45eaf9d33836029ea6376b68468a2e744824db23) | 2 | 104 KB |
| [opnsense/core](https://github.com/opnsense/core) | What the firewall OPNsense says about its own state | BSD-2-Clause | [`e4d087bf17`](https://github.com/opnsense/core/tree/e4d087bf172edaf93158757e89a23957b87a9b41) | 18 | 45 KB |
| [pfsense/pfsense](https://github.com/pfsense/pfsense) | Notices of the firewall pfSense | Apache-2.0 | [`9363ac5b86`](https://github.com/pfsense/pfsense/tree/9363ac5b8651a1c7a333180425ce7719070f95f9) | 6 | 579 KB |
| [dani-garcia/vaultwarden](https://github.com/dani-garcia/vaultwarden) | Logins and access to a password manager: its mails | AGPL-3.0 | [`967a1c785f`](https://github.com/dani-garcia/vaultwarden/tree/967a1c785fe1afd841329199d1ac460645185caf) | 67 | 95 KB |
| [md-raid-utilities/mdadm](https://github.com/md-raid-utilities/mdadm) | Disks of a RAID that fail, and copies that are missing | GPL-2.0-or-later | [`cd51e8a4f9`](https://github.com/md-raid-utilities/mdadm/tree/cd51e8a4f9f59535115cbf4c5b88036d47a70494) | 1 | 36 KB |
| [Sonarr/Sonarr](https://github.com/Sonarr/Sonarr) | Health checks of a program that people run at home | GPL-3.0 | [`f8e9c8e6c3`](https://github.com/Sonarr/Sonarr/tree/f8e9c8e6c363f4d8a225332f772afcff858f1109) | 1 | 182 KB |
| [YunoHost/yunohost](https://github.com/YunoHost/yunohost) | What a server for people who host at home says about its programs, backups and domains | AGPL-3.0 | [`c1525fd466`](https://github.com/YunoHost/yunohost/tree/c1525fd466eb8cc028fd75062fadbac9e63eed97) | 1 | 113 KB |
| [mail-in-a-box/mailinabox](https://github.com/mail-in-a-box/mailinabox) | The daily checks of a mail server | CC0-1.0 | [`85f1d9d11f`](https://github.com/mail-in-a-box/mailinabox/tree/85f1d9d11fd9b79bfa576e3541b3f55557103254) | 1 | 55 KB |
| [discourse/discourse](https://github.com/discourse/discourse) | Problems that a forum shows to its administrator | GPL-2.0-or-later | [`a953071b55`](https://github.com/discourse/discourse/tree/a953071b55bf6d70e0252e922725ccb3d4abc251) | 1 | 461 KB |
| [acmesh-official/acme.sh](https://github.com/acmesh-official/acme.sh) | Certificates that are renewed or not: its notices | GPL-3.0 | [`f5e0d74f84`](https://github.com/acmesh-official/acme.sh/tree/f5e0d74f8472e1088ee9c9b116da1e1ef609fe75) | 1 | 337 KB |
| [grokability/snipe-it](https://github.com/grokability/snipe-it) | Snipe-IT, an inventory: licenses and warranties that expire, and what somebody has to do | AGPL-3.0 | [`7b481b1d6d`](https://github.com/grokability/snipe-it/tree/7b481b1d6d38cdbe3adffe0e90396543c51f71ed) | 1 | 9 KB |
| [Radarr/Radarr](https://github.com/Radarr/Radarr) | Health checks of Radarr, by the makers of Sonarr | GPL-3.0 | [`214e453efb`](https://github.com/Radarr/Radarr/tree/214e453efb4a88e269bf61332b511b98c760efba) | 1 | 143 KB |
| [Lidarr/Lidarr](https://github.com/Lidarr/Lidarr) | Health checks of Lidarr, by the makers of Sonarr | GPL-3.0 | [`f602526932`](https://github.com/Lidarr/Lidarr/tree/f6025269321d67784e22215ec97e108a37d8099c) | 1 | 87 KB |
| [Prowlarr/Prowlarr](https://github.com/Prowlarr/Prowlarr) | Health checks of Prowlarr, by the makers of Sonarr | GPL-3.0 | [`0317c7b22f`](https://github.com/Prowlarr/Prowlarr/tree/0317c7b22fd784744c7663fdbaaa629a0cd316d3) | 1 | 52 KB |
| [seerr-team/seerr](https://github.com/seerr-team/seerr) | Seerr: requests to approve and pending restarts | MIT | [`262787e421`](https://github.com/seerr-team/seerr/tree/262787e4210189d66b8a7a5bd10d93c0bb9a7cd1) | 2 | 153 KB |
| [Readarr/Readarr](https://github.com/Readarr/Readarr) | Health checks of Readarr, by the makers of Sonarr | GPL-3.0 | [`0b79d3000d`](https://github.com/Readarr/Readarr/tree/0b79d3000d4e5f8425f499970b0190e2c421fceb) | 1 | 70 KB |

## Security detections

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [Azure/Azure-Sentinel](https://github.com/Azure/Azure-Sentinel) | Microsoft Sentinel | MIT | [`88d56fb0c0`](https://github.com/Azure/Azure-Sentinel/tree/88d56fb0c0f433b949809641be2a02ca253231d0) | 3,862 | 13 MB |
| [splunk/security_content](https://github.com/splunk/security_content) | Splunk | Apache-2.0 | [`f6a6e4210c`](https://github.com/splunk/security_content/tree/f6a6e4210c8d88053c8a3d9c0fcadb25db1213ba) | 2,268 | 10 MB |
| [panther-labs/panther-analysis](https://github.com/panther-labs/panther-analysis) | Panther | Apache-2.0 | [`18dd7fcd82`](https://github.com/panther-labs/panther-analysis/tree/18dd7fcd821a5f3547f4ac9358e29e9142437f11) | 877 | 4 MB |
| [crowdsecurity/hub](https://github.com/crowdsecurity/hub) | CrowdSec: attacks on web servers and SSH | MIT | [`a84cc3d901`](https://github.com/crowdsecurity/hub/tree/a84cc3d9012d412f48597a670f3735f1e151984e) | 804 | 1 MB |
| [chainguard-dev/osquery-defense-kit](https://github.com/chainguard-dev/osquery-defense-kit) | osquery | Apache-2.0 | [`7993e824af`](https://github.com/chainguard-dev/osquery-defense-kit/tree/7993e824afd068b0f936b6ab820de532782dab2f) | 163 | 739 KB |
| [coreruleset/coreruleset](https://github.com/coreruleset/coreruleset) | Attacks on websites that a firewall sees | Apache-2.0 | [`b8531dd5b7`](https://github.com/coreruleset/coreruleset/tree/b8531dd5b73cff9adf30bc3f05cc393c25cbd3f2) | 27 | 758 KB |
| [falcosecurity/rules](https://github.com/falcosecurity/rules) | What programs do in a container or a server that they shouldn't | Apache-2.0 | [`e7b066bfbc`](https://github.com/falcosecurity/rules/tree/e7b066bfbc8d81226ca5fa3e95ffd4dee38a2428) | 3 | 235 KB |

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
| [EnterpriseDB/barman](https://github.com/EnterpriseDB/barman) | Backups of PostgreSQL with Barman: its messages, in the code | GPL-3.0 | [`ee8e319f1d`](https://github.com/EnterpriseDB/barman/tree/ee8e319f1d35450e5bcb02de8f230012dd8baadf) | 52 | 2 MB |
| [jimsalterjrs/sanoid](https://github.com/jimsalterjrs/sanoid) | Snapshots and copies of ZFS: its messages, in the code | GPL-3.0 | [`d39b51a013`](https://github.com/jimsalterjrs/sanoid/tree/d39b51a013081e86bb26a6859866c34d98c39ea3) | 2 | 149 KB |
| [rsnapshot/rsnapshot](https://github.com/rsnapshot/rsnapshot) | Backups with rsnapshot: its messages, in the code | GPL-2.0-or-later | [`7b6b084a3c`](https://github.com/rsnapshot/rsnapshot/tree/7b6b084a3cb154fb2e454b70fdb66b955ca91308) | 1 | 221 KB |
| [healthchecks/healthchecks](https://github.com/healthchecks/healthchecks) | Jobs that didn't report: what Healthchecks sends | BSD-3-Clause | [`5be35706cf`](https://github.com/healthchecks/healthchecks/tree/5be35706cf0a054fab1aff4d52ec3aa1e9a97ebc) | 94 | 165 KB |
| [jhuckaby/Cronicle](https://github.com/jhuckaby/Cronicle) | Scheduled jobs: what Cronicle sends | MIT | [`e47e3dbbce`](https://github.com/jhuckaby/Cronicle/tree/e47e3dbbce82a87b4682e4dd7a81a6409dc3e30c) | 6 | 3 KB |
| [systemd/systemd](https://github.com/systemd/systemd) | What systemd writes about services and jobs | LGPL-2.1-or-later | [`117027911e`](https://github.com/systemd/systemd/tree/117027911e0723a497885b6709775247357a206c) | 1 | 40 KB |
| [argoproj/argo-cd](https://github.com/argoproj/argo-cd) | Deployments: what Argo CD sends and writes in its log | Apache-2.0 | [`afca940b99`](https://github.com/argoproj/argo-cd/tree/afca940b99eef84f44618ef3f57b50320ae827da) | 586 | 9 MB |
| [pbs-plus/pbs-plus](https://github.com/pbs-plus/pbs-plus) | Backups with PBS Plus: what it sends | MIT | [`94aba49a70`](https://github.com/pbs-plus/pbs-plus/tree/94aba49a703e93bfa967834e9c4e79d5e6d0500b) | 22 | 4 KB |
| [nicotsx/zerobyte](https://github.com/nicotsx/zerobyte) | Backups with Zerobyte: what it sends | AGPL-3.0 | [`28f268dcab`](https://github.com/nicotsx/zerobyte/tree/28f268dcab80a43afc1f075b16e043c8f2f62f80) | 1 | 17 KB |
| [coollabsio/coolify](https://github.com/coollabsio/coolify) | Deployments, backups and servers: what Coolify sends | Apache-2.0 | [`93b31072a0`](https://github.com/coollabsio/coolify/tree/93b31072a023f48bc26a1fc873e4be7d19028672) | 55 | 222 KB |
| [jenkinsci/jenkins](https://github.com/jenkinsci/jenkins) | What Jenkins shows to its administrators | MIT | [`74f27134e6`](https://github.com/jenkinsci/jenkins/tree/74f27134e6c6ae99013cca60309fe8f9880c1abd) | 33 | 26 KB |
| [gitlabhq/gitlabhq](https://github.com/gitlabhq/gitlabhq) | Pipelines, tokens and domains: the mails of GitLab, without its paid part | MIT | [`d7b9a6176a`](https://github.com/gitlabhq/gitlabhq/tree/d7b9a6176ab4e279465ba3ee09922cde2b74de47) | 125 | 3 MB |

## Updates

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [crazy-max/diun](https://github.com/crazy-max/diun) | New container images: what Diun sends | MIT | [`585c88dfb7`](https://github.com/crazy-max/diun/tree/585c88dfb72881550669cc9629e66d447d151f42) | 39 | 105 KB |
| [containrrr/watchtower](https://github.com/containrrr/watchtower) | Updated containers: what Watchtower sends | Apache-2.0 | [`ca0e86e824`](https://github.com/containrrr/watchtower/tree/ca0e86e824ec05389ab972ea97d04d4bf0476e90) | 23 | 103 KB |
| [mvo5/unattended-upgrades](https://github.com/mvo5/unattended-upgrades) | Updates of Debian and Ubuntu: its messages, in the code | GPL-2.0-or-later | [`7ad40e4d10`](https://github.com/mvo5/unattended-upgrades/tree/7ad40e4d1007aae7b18f2d934886221677415362) | 1 | 137 KB |
| [home-assistant/core](https://github.com/home-assistant/core) | Home Assistant: what its integrations ask to repair or update, among other texts | Apache-2.0 | [`1fe679f4b5`](https://github.com/home-assistant/core/tree/1fe679f4b5221e52253fedf700e4737c778b0b15) | 1,186 | 6 MB |
| [rpm-software-management/dnf](https://github.com/rpm-software-management/dnf) | Updates of Fedora and others: what dnf-automatic sends | GPL-2.0-or-later | [`8b68b9c0a4`](https://github.com/rpm-software-management/dnf/tree/8b68b9c0a4b1a50d38bdc7dc681e7ecbb4cb5187) | 1 | 7 KB |
| [liske/needrestart](https://github.com/liske/needrestart) | What has to be restarted after an update | GPL-2.0-or-later | [`42452958e2`](https://github.com/liske/needrestart/tree/42452958e2739b1c7d1ccb262a7e8cf1f451da0d) | 2 | 50 KB |
| [nextcloud/server](https://github.com/nextcloud/server) | Updates of Nextcloud and its apps, and what it checks of its server | AGPL-3.0 | [`9bc20d5a1b`](https://github.com/nextcloud/server/tree/9bc20d5a1b7e1e1aa502208cbc8bf44291f3d39a) | 60 | 137 KB |
| [getwud/wud](https://github.com/getwud/wud) | New container images: what What's up Docker sends | MIT | [`49de2a56c6`](https://github.com/getwud/wud/tree/49de2a56c629a960b31129304bc788b800955963) | 1 | 52 KB |
| [endoflife-date/endoflife.date](https://github.com/endoflife-date/endoflife.date) | Dates of the end of support of 490 products | MIT | [`04b0732fbc`](https://github.com/endoflife-date/endoflife.date/tree/04b0732fbc1f428c0aa32d78d678acec1f13e551) | 490 | 3 MB |
| [WordPress/WordPress](https://github.com/WordPress/WordPress) | Updates of WordPress, its plugins and themes: its mails, and what it checks of a site | GPL-2.0-or-later | [`2c2ad8bf7e`](https://github.com/WordPress/WordPress/tree/2c2ad8bf7e54457732aa89a3d62f3bc299710898) | 2 | 215 KB |
| [GNOME/gnome-software](https://github.com/GNOME/gnome-software) | Updates of a Linux desktop: its notices | GPL-2.0-or-later | [`481bab7891`](https://github.com/GNOME/gnome-software/tree/481bab7891b3aa4d3bcd9dc5a95f92faf6e6d035) | 2 | 108 KB |
| [canonical/snapd](https://github.com/canonical/snapd) | Updates of snaps: its notices | GPL-3.0 | [`d0b0555ad2`](https://github.com/canonical/snapd/tree/d0b0555ad2209da2ca42d570da1bee6fc1320eb1) | 6 | 94 KB |
| [joomla/joomla-cms](https://github.com/joomla/joomla-cms) | Joomla: its mails and notices about updates, support and scheduled tasks | GPL-2.0-or-later | [`394c836acc`](https://github.com/joomla/joomla-cms/tree/394c836acc89ccc70b47d1beaa9eeb7e8e0b96da) | 7 | 51 KB |
| [drupal/drupal](https://github.com/drupal/drupal) | Drupal: its mails about updates and the end of support | GPL-2.0-or-later | [`4c33572c75`](https://github.com/drupal/drupal/tree/4c33572c75067d21d3aa25e90e017c0376c1f404) | 4 | 26 KB |
| [moodle/moodle](https://github.com/moodle/moodle) | Moodle: updates, secrets that expire and tasks that don't run | GPL-3.0 | [`a8cfae9d7a`](https://github.com/moodle/moodle/tree/a8cfae9d7aa3eab9c4771e5f667eef0f60c92b2c) | 2 | 205 KB |
| [matomo-org/matomo](https://github.com/matomo-org/matomo) | Matomo: updates, licenses and its own checks | GPL-3.0 | [`d9520763eb`](https://github.com/matomo-org/matomo/tree/d9520763eb1431ce9c62cf65edefba97747db925) | 3 | 85 KB |
| [webmin/webmin](https://github.com/webmin/webmin) | Webmin: packages, restarts and what it checks | BSD-3-Clause | [`98556c2689`](https://github.com/webmin/webmin/tree/98556c2689cbada7e7be57141230aca173903fb7) | 4 | 111 KB |
| [goauthentik/authentik](https://github.com/goauthentik/authentik) | authentik: new versions. This file is under MIT, its enterprise folder isn't | MIT | [`9072152815`](https://github.com/goauthentik/authentik/tree/90721528152c8b4f224b65191b63f7d8806b96ca) | 1 | 4 KB |
| [mag37/dockcheck](https://github.com/mag37/dockcheck) | New container images: what dockcheck sends | GPL-3.0 | [`3b092ae3da`](https://github.com/mag37/dockcheck/tree/3b092ae3da569fc78d2ae3f338cf2428d6ba41d5) | 2 | 51 KB |
| [NixOS/nixpkgs](https://github.com/NixOS/nixpkgs) | What changes for who upgrades NixOS | MIT | [`6fd3345e7e`](https://github.com/NixOS/nixpkgs/tree/6fd3345e7e96487542b5d364adb7ddb331feb2da) | 28 | 965 KB |
| [openstack/cinder](https://github.com/openstack/cinder) | What its team tells who upgrades it, and what it writes in its log | Apache-2.0 | [`1a46a80cc4`](https://github.com/openstack/cinder/tree/1a46a80cc441a590685466798143b79da7852e3c) | 2,799 | 30 MB |
| [openstack/nova](https://github.com/openstack/nova) | What its team tells who upgrades it | Apache-2.0 | [`f965b100c4`](https://github.com/openstack/nova/tree/f965b100c43f86fb9a92da68223ce60fce532bcb) | 1,217 | 717 KB |
| [openstack/neutron](https://github.com/openstack/neutron) | What its team tells who upgrades it | Apache-2.0 | [`07b646c8bd`](https://github.com/openstack/neutron/tree/07b646c8bd468d5c8a6feb891bbe77aeb6b47c16) | 742 | 332 KB |
| [openstack/keystone](https://github.com/openstack/keystone) | What its team tells who upgrades it | Apache-2.0 | [`bd7019c1d0`](https://github.com/openstack/keystone/tree/bd7019c1d0638e43773ceeb05b8e4455e0201bc5) | 399 | 272 KB |
| [openstack/glance](https://github.com/openstack/glance) | What its team tells who upgrades it | Apache-2.0 | [`6e78561400`](https://github.com/openstack/glance/tree/6e785614000210615a12a50abf5b4879d06efd5c) | 231 | 177 KB |
| [openstack/ironic](https://github.com/openstack/ironic) | What its team tells who upgrades it | Apache-2.0 | [`bf69e2ff2b`](https://github.com/openstack/ironic/tree/bf69e2ff2b8322c3f4350223c4f2e059660d4dd8) | 1,781 | 757 KB |
| [openstack/octavia](https://github.com/openstack/octavia) | What its team tells who upgrades it | Apache-2.0 | [`3a4942cab2`](https://github.com/openstack/octavia/tree/3a4942cab2dcfb33753e8ae148825bcd5d768e3c) | 492 | 144 KB |
| [openstack/manila](https://github.com/openstack/manila) | What its team tells who upgrades it, and what it writes in its log | Apache-2.0 | [`415064aa99`](https://github.com/openstack/manila/tree/415064aa991b1382ddebed47fa6028c96f4b0e3f) | 1,805 | 18 MB |
| [openstack/kolla-ansible](https://github.com/openstack/kolla-ansible) | What its team tells who upgrades it | Apache-2.0 | [`3420c01679`](https://github.com/openstack/kolla-ansible/tree/3420c01679d0a9c0d8d62a5917d73c7be80a5047) | 1,371 | 382 KB |
| [openstack/openstack-ansible](https://github.com/openstack/openstack-ansible) | What its team tells who upgrades it | Apache-2.0 | [`1599fbcc24`](https://github.com/openstack/openstack-ansible/tree/1599fbcc2448f915996196e8a5a78ed18217c0e1) | 1,500 | 605 KB |
| [linuxserver/docker-documentation](https://github.com/linuxserver/docker-documentation) | What changed in each image of LinuxServer.io, by its maintainers | GPL-3.0 | [`274a56cb09`](https://github.com/linuxserver/docker-documentation/tree/274a56cb0979b697206a44562f92bcb59ed829c0) | 232 | 4 MB |
| [freebsd/freebsd-ports](https://github.com/freebsd/freebsd-ports) | What to do after updating a program of FreeBSD, by those who maintain it | BSD-2-Clause | [`9ec7d143a3`](https://github.com/freebsd/freebsd-ports/tree/9ec7d143a37140f8b940bbac950e7c0c346ca965) | 2 | 824 KB |
| [ImranR98/Obtainium](https://github.com/ImranR98/Obtainium) | Obtainium: updated Android apps | GPL-3.0 | [`6d104b8a48`](https://github.com/ImranR98/Obtainium/tree/6d104b8a485e03a9c6d9ef8b6986f55b5291cc2e) | 1 | 50 KB |
| [OctoPrint/OctoPrint](https://github.com/OctoPrint/OctoPrint) | OctoPrint: finished updates and restarts | AGPL-3.0 | [`7ec56f4b56`](https://github.com/OctoPrint/OctoPrint/tree/7ec56f4b563c3d410651f188ddf71403fae34764) | 1 | 481 KB |
| [IceWhaleTech/CasaOS-UI](https://github.com/IceWhaleTech/CasaOS-UI) | CasaOS: finished updates | Apache-2.0 | [`400a22c120`](https://github.com/IceWhaleTech/CasaOS-UI/tree/400a22c120e9f14b6e5c2276f9b79253acf95f35) | 1 | 23 KB |
| [runtipi/runtipi](https://github.com/runtipi/runtipi) | Runtipi: installed and updated apps | GPL-3.0 | [`f89be811e3`](https://github.com/runtipi/runtipi/tree/f89be811e3ae05871dc9ed2d5d8181381eb9977e) | 1 | 47 KB |
| [ajenti/ajenti](https://github.com/ajenti/ajenti) | Ajenti: installed plugins that need a restart | MIT | [`ec9ca6201a`](https://github.com/ajenti/ajenti/tree/ec9ca6201ac2fee9bd844b6d7d994a6c50c875f0) | 1 | 6 KB |
| [home-assistant/frontend](https://github.com/home-assistant/frontend) | Home Assistant: updated firmware and pending restarts | Apache-2.0 | [`cb8a118a58`](https://github.com/home-assistant/frontend/tree/cb8a118a5801fe8e7ff15bc3960924edd437a320) | 1 | 884 KB |
| [MISP/MISP](https://github.com/MISP/MISP) | MISP: updates that need somebody | AGPL-3.0 | [`316ebb14cc`](https://github.com/MISP/MISP/tree/316ebb14cc6af5c1dff134f94196f765f4d83c21) | 1 | 2 MB |
| [zammad/zammad](https://github.com/zammad/zammad) | Zammad: installed packages and pending restarts | AGPL-3.0 | [`004720d8d3`](https://github.com/zammad/zammad/tree/004720d8d320e9dc69fc5e172a7485b45210a544) | 1 | 1 MB |
| [frappe/frappe](https://github.com/frappe/frappe) | Frappe: updated applications and what an administrator has to do | MIT | [`9252a28510`](https://github.com/frappe/frappe/tree/9252a285102cf08845891513028c062914fc5b3c) | 1 | 2 MB |
| [NodeBB/NodeBB](https://github.com/NodeBB/NodeBB) | NodeBB: finished updates | GPL-3.0 | [`5d7baeec93`](https://github.com/NodeBB/NodeBB/tree/5d7baeec93e69f8287a60b99fb269d7de32d288f) | 83 | 226 KB |
| [inventree/InvenTree](https://github.com/inventree/InvenTree) | InvenTree: installed plugins and pending restarts | MIT | [`1572eed44d`](https://github.com/inventree/InvenTree/tree/1572eed44df1bf8cd03aa0281090731bf85ff542) | 1 | 498 KB |
| [passbolt/passbolt_api](https://github.com/passbolt/passbolt_api) | Passbolt: updates of the server | AGPL-3.0 | [`c77ea0a8f6`](https://github.com/passbolt/passbolt_api/tree/c77ea0a8f6b81590a3e5329045334dba3c024118) | 1 | 307 KB |

## Messages about attacks

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [fail2ban/fail2ban](https://github.com/fail2ban/fail2ban) | What fail2ban sends when it bans an address | GPL-2.0-or-later | [`749cbebceb`](https://github.com/fail2ban/fail2ban/tree/749cbebcebb42457b0049b528e27721b779d70ac) | 15 | 26 KB |
| [crowdsecurity/crowdsec](https://github.com/crowdsecurity/crowdsec) | What CrowdSec sends when it bans an address | MIT | [`812f8b1023`](https://github.com/crowdsecurity/crowdsec/tree/812f8b102336812ee8540c1ca3276c6bf40aca00) | 7 | 8 KB |
| [ntop/ntopng](https://github.com/ntop/ntopng) | Floods, scans and risky traffic that a network monitor reports | GPL-3.0 | [`254ace6976`](https://github.com/ntop/ntopng/tree/254ace6976ae2355860bd09376772b31281bb83f) | 1 | 956 KB |
| [PHPIDS/PHPIDS](https://github.com/PHPIDS/PHPIDS) | Attacks on websites that an intrusion detector for PHP sees | LGPL-3.0 | [`dfc1476e4f`](https://github.com/PHPIDS/PHPIDS/tree/dfc1476e4ffe9f1dde72c0954912411082a17597) | 1 | 32 KB |
| [wargio/naxsi](https://github.com/wargio/naxsi) | Attacks on websites that a firewall for nginx sees | GPL-3.0 | [`82c8e73252`](https://github.com/wargio/naxsi/tree/82c8e732527818fc8a3d9e460a6d75e931782671) | 6 | 32 KB |
| [zeek/zeek](https://github.com/zeek/zeek) | What a network monitor notices: scans, guessed passwords and certificates | BSD-3-Clause | [`13366d62d5`](https://github.com/zeek/zeek/tree/13366d62d5eff903623ccc9bd00491f438098b85) | 495 | 3 MB |

## Security settings

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [prowler-cloud/prowler](https://github.com/prowler-cloud/prowler) | Unsafe settings in clouds, Kubernetes, GitHub and Microsoft 365: what Prowler says when a check fails, in the code | Apache-2.0 | [`f15e0fbc29`](https://github.com/prowler-cloud/prowler/tree/f15e0fbc29140fedd21736588cf2cc5bec4a4194) | 5,936 | 11 MB |
| [Checkmarx/kics](https://github.com/Checkmarx/kics) | Unsafe settings in Terraform, Kubernetes, Docker and others | Apache-2.0 | [`535abc54eb`](https://github.com/Checkmarx/kics/tree/535abc54eb2aa5e09b2800e0a008b10e2bf2296b) | 1,813 | 1 MB |
| [aquasecurity/trivy-checks](https://github.com/aquasecurity/trivy-checks) | Unsafe settings that Trivy finds | MIT | [`fd2e4aa176`](https://github.com/aquasecurity/trivy-checks/tree/fd2e4aa176435993db3234b315a0fd87232efaff) | 1,103 | 2 MB |

## Kubernetes events

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [kubernetes/kubernetes](https://github.com/kubernetes/kubernetes) | What Kubernetes reports about its nodes, pods, volumes and jobs | Apache-2.0 | [`61b3841fb8`](https://github.com/kubernetes/kubernetes/tree/61b3841fb8dc311affbbc448a5a98760ee44a363) | 1,756 | 29 MB |
| [longhorn/longhorn-manager](https://github.com/longhorn/longhorn-manager) | Replicated volumes, snapshots and backups | Apache-2.0 | [`f71d69dd41`](https://github.com/longhorn/longhorn-manager/tree/f71d69dd41a3d7635162ca422b0f895b7d02c59b) | 86 | 3 MB |
| [cert-manager/cert-manager](https://github.com/cert-manager/cert-manager) | Certificates that are issued and renewed | Apache-2.0 | [`d8585dac78`](https://github.com/cert-manager/cert-manager/tree/d8585dac781523e0638d7c583c7e7a4793d8ec3a) | 742 | 8 MB |
| [zalando/postgres-operator](https://github.com/zalando/postgres-operator) | PostgreSQL clusters of another operator | MIT | [`0124cf077d`](https://github.com/zalando/postgres-operator/tree/0124cf077d39380536a0ca31b552ec3005c90f8c) | 129 | 2 MB |
| [argoproj/argo-rollouts](https://github.com/argoproj/argo-rollouts) | Deployments in steps | Apache-2.0 | [`0c1c2cd923`](https://github.com/argoproj/argo-rollouts/tree/0c1c2cd923e07bb3b64cd8f3c0d61d8a66198d32) | 437 | 7 MB |
| [argoproj/argo-workflows](https://github.com/argoproj/argo-workflows) | Jobs with several steps | Apache-2.0 | [`5f1984c0e8`](https://github.com/argoproj/argo-workflows/tree/5f1984c0e85f7290b1275a0eef5eccd4e18cd4b4) | 521 | 6 MB |
| [kedacore/keda](https://github.com/kedacore/keda) | Applications that grow with their work | Apache-2.0 | [`37545b82d8`](https://github.com/kedacore/keda/tree/37545b82d82f44e02db88dc32659b5521d652298) | 373 | 4 MB |

## Only to test

`training/heldout.py` turns the labels of their authors into our natures and kinds, in [heldout.jsonl](heldout.jsonl).
The messages of most of these tools are in [heldout.toml](heldout.toml). The releases of one of ten projects are only to test too. There are also 25 messages, or fewer, of each of 12 classes of
[Emerging Threats](https://rules.emergingthreats.net/open/) (BSD-3-Clause), in [raw/emerging-threats.jsonl](raw/emerging-threats.jsonl) because its rules change every day.
Those don't say which kind of security it is.
`training/gather.py` leaves out of the training texts what says the same as one of these.

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [gravitational/teleport](https://github.com/gravitational/teleport) | Audit events of Teleport, with the type that its authors give to each | AGPL-3.0 | [`1283425b60`](https://github.com/gravitational/teleport/tree/1283425b60ec5f60d509ba4c791183d452923ff7) | 1 | 112 KB |
| [projectdiscovery/nuclei-templates](https://github.com/projectdiscovery/nuclei-templates) | Flaws of 2026, unsafe settings and default passwords, in folders that its authors chose | MIT | [`38ca6523a9`](https://github.com/projectdiscovery/nuclei-templates/tree/38ca6523a992b3fd870f7bbc163236d91504f11a) | 2,274 | 4 MB |
| [nicholas-fedor/watchtower](https://github.com/nicholas-fedor/watchtower) | What it sends about updates, jobs and tasks, with the name that its code gives to each | Apache-2.0 | [`da3a36af97`](https://github.com/nicholas-fedor/watchtower/tree/da3a36af9744867fe5d1b1728c95ca19608a56a1) | 1 | 27 KB |
| [pyouroboros/ouroboros](https://github.com/pyouroboros/ouroboros) | What it sends about updates, jobs and tasks, with the name that its code gives to each | MIT | [`fee45f2dbf`](https://github.com/pyouroboros/ouroboros/tree/fee45f2dbf6eb3fc3ddab7473ca60df515aedc1f) | 1 | 2 KB |
| [Quenary/tugtainer](https://github.com/Quenary/tugtainer) | What it sends about updates, jobs and tasks, with the name that its code gives to each | MIT | [`9584a3e203`](https://github.com/Quenary/tugtainer/tree/9584a3e203632001608b163c307649ca93af5c8a) | 209 | 934 KB |
| [umami-software/umami](https://github.com/umami-software/umami) | What it sends about updates, jobs and tasks, with the name that its code gives to each | MIT | [`71b7be5424`](https://github.com/umami-software/umami/tree/71b7be542490e6b7b342e4cf6873af592fbc1833) | 1 | 28 KB |
| [super-productivity/super-productivity](https://github.com/super-productivity/super-productivity) | What it sends about updates, jobs and tasks, with the name that its code gives to each | MIT | [`5a2fae8e5a`](https://github.com/super-productivity/super-productivity/tree/5a2fae8e5a43557a7a341415d455a7cdbe784d58) | 1 | 232 KB |
| [Start9Labs/start-technologies](https://github.com/Start9Labs/start-technologies) | What it sends about updates, jobs and tasks, with the name that its code gives to each | MIT | [`2a23ec24f5`](https://github.com/Start9Labs/start-technologies/tree/2a23ec24f5fe4f9e514e33bd33c624bb04c63387) | 1 | 15 KB |
| [Homebrew/brew](https://github.com/Homebrew/brew) | What it sends about updates, jobs and tasks, with the name that its code gives to each | BSD-2-Clause | [`89c9d5c110`](https://github.com/Homebrew/brew/tree/89c9d5c11080741e86132cc81a7e35da068697af) | 1 | 6 KB |
| [dagster-io/dagster](https://github.com/dagster-io/dagster) | What it sends about updates, jobs and tasks, with the name that its code gives to each | Apache-2.0 | [`f368dc5fc8`](https://github.com/dagster-io/dagster/tree/f368dc5fc892f5de8ebfe2dd7d39fe668da0ef12) | 1 | 10 KB |
| [go-vikunja/vikunja](https://github.com/go-vikunja/vikunja) | What it sends about updates, jobs and tasks, with the name that its code gives to each | AGPL-3.0 | [`cbf190831d`](https://github.com/go-vikunja/vikunja/tree/cbf190831d5e2c04e5051440b614a103db9a8eea) | 1 | 12 KB |
| [donetick/donetick](https://github.com/donetick/donetick) | What it sends about updates, jobs and tasks, with the name that its code gives to each | AGPL-3.0 | [`c4f2e5fcb4`](https://github.com/donetick/donetick/tree/c4f2e5fcb46d1083cfcdede265b3766e1a415a63) | 1 | 20 KB |
| [kanboard/kanboard](https://github.com/kanboard/kanboard) | What it sends about updates, jobs and tasks, with the name that its code gives to each | MIT | [`6f1742c231`](https://github.com/kanboard/kanboard/tree/6f1742c23198218a6bfd19c76c1e7548998bd6bc) | 1 | 7 KB |
| [ellite/Wallos](https://github.com/ellite/Wallos) | What it sends about updates, jobs and tasks, with the name that its code gives to each | GPL-3.0 | [`47165bac10`](https://github.com/ellite/Wallos/tree/47165bac10647a073f979b7570c6b7b91d8ef395) | 1 | 34 KB |
| [gocd/gocd](https://github.com/gocd/gocd) | What it sends about updates, jobs and tasks, with the name that its code gives to each | Apache-2.0 | [`6645a5165a`](https://github.com/gocd/gocd/tree/6645a5165ae2e85ba804121ae7c1788a04110a88) | 616 | 2 MB |
| [glpi-project/glpi](https://github.com/glpi-project/glpi) | What it sends about updates, jobs and tasks, with the name that its code gives to each | GPL-3.0 | [`c0bb8479cd`](https://github.com/glpi-project/glpi/tree/c0bb8479cd945f5097e0cf5ed6a7c44718bc134f) | 25 | 425 KB |
| [go-gitea/gitea](https://github.com/go-gitea/gitea) | What it sends about updates, jobs and tasks, with the name that its code gives to each | MIT | [`b05668f1bd`](https://github.com/go-gitea/gitea/tree/b05668f1bd15d15c0705fddf70e966ac19902ae7) | 1 | 314 KB |
| [home-assistant/apps](https://github.com/home-assistant/apps) | New versions that each app of Home Assistant installed, from the lists of its changes | Apache-2.0 | [`367c44eca5`](https://github.com/home-assistant/apps/tree/367c44eca5debfe188867fadc28a609687bc01cb) | 25 | 227 KB |
| [moghtech/komodo](https://github.com/moghtech/komodo) | What Komodo sends, with its type of alert | GPL-3.0 | [`92fd75dedf`](https://github.com/moghtech/komodo/tree/92fd75dedf355ed0f92bfcdcb8e3fa32ce869451) | 1 | 32 KB |
| [henrygd/beszel](https://github.com/henrygd/beszel) | What Beszel sends, with its type of alert | MIT | [`53cedefe2a`](https://github.com/henrygd/beszel/tree/53cedefe2a58fa75c79c97155a6103a0b5e5f172) | 34 | 328 KB |
| [DependencyTrack/dependency-track](https://github.com/DependencyTrack/dependency-track) | What Dependency-Track sends, with its group | Apache-2.0 | [`f1f870cf74`](https://github.com/DependencyTrack/dependency-track/tree/f1f870cf74524b276a677c8300a9b7dbf4a11e4b) | 1 | 28 KB |
| [cloud-incident-reports](https://zenodo.org/records/14010282) | Incidents of AWS, Azure and Google Cloud, 2016 to 2024, with symptoms that three researchers labeled | CC-BY-4.0 | v1 | 1 | 6 MB |

## Logs of programs

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [apache/airflow](https://github.com/apache/airflow) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`bd4aec3f9b`](https://github.com/apache/airflow/tree/bd4aec3f9bdc3fa1d34b1c8b26c141b4870e75b8) | 3,400 | 29 MB |
| [seaweedfs/seaweedfs](https://github.com/seaweedfs/seaweedfs) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`c35e314f35`](https://github.com/seaweedfs/seaweedfs/tree/c35e314f35250a3269df39b61432dcef282392a4) | 4,610 | 51 MB |
| [kubevirt/kubevirt](https://github.com/kubevirt/kubevirt) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`8b7cfeb4bc`](https://github.com/kubevirt/kubevirt/tree/8b7cfeb4bc1634d428411b9d2f43b67f37c7d246) | 1,738 | 18 MB |
| [velero-io/velero](https://github.com/velero-io/velero) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`60061032ee`](https://github.com/velero-io/velero/tree/60061032ee86ededdd53716e5a73f0f48f1ffead) | 885 | 9 MB |
| [goharbor/harbor](https://github.com/goharbor/harbor) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`d6fb13fa7a`](https://github.com/goharbor/harbor/tree/d6fb13fa7adfb8575490e8b2de95d38e16b1785e) | 1,618 | 7 MB |
| [kubernetes-csi/external-snapshotter](https://github.com/kubernetes-csi/external-snapshotter) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`e28f8763af`](https://github.com/kubernetes-csi/external-snapshotter/tree/e28f8763af9863f09b39828ce25228f4dbc43581) | 67 | 1 MB |
| [vitessio/vitess](https://github.com/vitessio/vitess) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`c554965221`](https://github.com/vitessio/vitess/tree/c554965221610ea140727844d2140e46960d7438) | 2,032 | 37 MB |
| [k3s-io/k3s](https://github.com/k3s-io/k3s) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`e5d2c97f9f`](https://github.com/k3s-io/k3s/tree/e5d2c97f9f0038388ed808ede52df86a6d492595) | 274 | 2 MB |
| [openshift/hive](https://github.com/openshift/hive) | Why an installation of OpenShift fails, and what it writes in its log | Apache-2.0 | [`3245d3a0d3`](https://github.com/openshift/hive/tree/3245d3a0d36b84f9479be83ee5c464663c0bb4b3) | 184 | 3 MB |
| [cilium/cilium](https://github.com/cilium/cilium) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`a6620aa8fe`](https://github.com/cilium/cilium/tree/a6620aa8fede33c2e245ab3d35f39b992047518a) | 3,344 | 25 MB |
| [rancher/rancher](https://github.com/rancher/rancher) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`f9f7a1ff02`](https://github.com/rancher/rancher/tree/f9f7a1ff020955f218bf43542485d618ae158474) | 2,762 | 23 MB |
| [saltstack/salt](https://github.com/saltstack/salt) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`e25996f4fc`](https://github.com/saltstack/salt/tree/e25996f4fcc9b9639e6f518d04921b687a4d336e) | 997 | 19 MB |
| [operator-framework/operator-lifecycle-manager](https://github.com/operator-framework/operator-lifecycle-manager) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`0c44dbd98f`](https://github.com/operator-framework/operator-lifecycle-manager/tree/0c44dbd98f2e47696f1e1c9c64f142ae4b1634f1) | 494 | 4 MB |
| [kubernetes-sigs/cluster-api](https://github.com/kubernetes-sigs/cluster-api) | What it writes in its log about jobs, copies and updates | Apache-2.0 | [`151a1566a9`](https://github.com/kubernetes-sigs/cluster-api/tree/151a1566a9a5783c0f473f76dcaa940c65f50e74) | 281 | 4 MB |
| [blakeblackshear/frigate](https://github.com/blakeblackshear/frigate) | What it writes in its log about jobs, copies and updates | MIT | [`9e4d0a6ba1`](https://github.com/blakeblackshear/frigate/tree/9e4d0a6ba192bceeb86e49c33c7bd16833b1eb0b) | 496 | 5 MB |
| [freeipa/freeipa](https://github.com/freeipa/freeipa) | What it writes in its log about jobs, copies and updates | GPL-3.0 | [`2086d1bc61`](https://github.com/freeipa/freeipa/tree/2086d1bc61625ba8403eea35a8cd27c4350f2f66) | 491 | 9 MB |

## Accounts, licenses and tasks

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [bitwarden/clients](https://github.com/bitwarden/clients) | Trials and subscriptions that end | GPL-3.0 | [`9d3469aab7`](https://github.com/bitwarden/clients/tree/9d3469aab701798f48d56f7cf88e44332702cdd6) | 1 | 703 KB |
| [grocy/grocy](https://github.com/grocy/grocy) | Tasks, chores and products that are due | MIT | [`363b771d62`](https://github.com/grocy/grocy/tree/363b771d62f4af5fb567aa8c8ed3c9d407af67cd) | 1 | 43 KB |
| [TryGhost/Ghost](https://github.com/TryGhost/Ghost) | Subscriptions that end | MIT | [`dee96600de`](https://github.com/TryGhost/Ghost/tree/dee96600de512d6d4ff99b0392fdc169f561bfa7) | 1 | 9 KB |
| [owncloud/core](https://github.com/owncloud/core) | Licenses that end | AGPL-3.0 | [`0ea13ee6de`](https://github.com/owncloud/core/tree/0ea13ee6de9d1b4dbac4bf0ae5e6b8b38e3bac28) | 1 | 22 KB |
| [firefly-iii/firefly-iii](https://github.com/firefly-iii/firefly-iii) | Payments that are late | AGPL-3.0 | [`37a3ffe413`](https://github.com/firefly-iii/firefly-iii/tree/37a3ffe413aced383cc3f3037b79030f5e2ee26a) | 16 | 413 KB |
| [frappe/erpnext](https://github.com/frappe/erpnext) | Quotations, orders and payments that are late | GPL-3.0 | [`e53e0bb992`](https://github.com/frappe/erpnext/tree/e53e0bb9920254537529e952f06c09ee10818743) | 1 | 3 MB |
| [matteocorti/check_ssl_cert](https://github.com/matteocorti/check_ssl_cert) | Certificates that end | GPL-3.0 | [`e60435d98f`](https://github.com/matteocorti/check_ssl_cert/tree/e60435d98f5ad6ec10857999432093d54ab8a323) | 1 | 335 KB |
| [openbao/openbao](https://github.com/openbao/openbao) | Certificates that end | MPL-2.0 | [`5119841323`](https://github.com/openbao/openbao/tree/5119841323e1b1e6e70c32da74ce3ef870e15fd3) | 1 | 13 KB |
| [instructure/canvas-lms](https://github.com/instructure/canvas-lms) | Keys that end | AGPL-3.0 | [`1c9f0bb801`](https://github.com/instructure/canvas-lms/tree/1c9f0bb8013ed69c4f2efe11fd483025469b7e6c) | 1 | 1 KB |

## Clusters and copies of data

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [apache/kafka](https://github.com/apache/kafka) | What it writes in its log when its copies or members fail | Apache-2.0 | [`001f22a8f4`](https://github.com/apache/kafka/tree/001f22a8f43c31274d29c901560ec3b390148c15) | 3,184 | 25 MB |
| [apache/zookeeper](https://github.com/apache/zookeeper) | What it writes in its log when its copies or members fail | Apache-2.0 | [`2af5728643`](https://github.com/apache/zookeeper/tree/2af572864349715886bac92d494926ca53c71335) | 397 | 3 MB |
| [apache/cassandra](https://github.com/apache/cassandra) | What it writes in its log when its copies or members fail | Apache-2.0 | [`afbf83d68d`](https://github.com/apache/cassandra/tree/afbf83d68d22b5106082adc076b26606aa33b58d) | 3,284 | 29 MB |
| [apache/hbase](https://github.com/apache/hbase) | What it writes in its log when its copies or members fail | Apache-2.0 | [`e064f1c16b`](https://github.com/apache/hbase/tree/e064f1c16bb42c0d00b8c6fcd7623f7c39aa11e1) | 1,211 | 12 MB |
| [apache/hadoop](https://github.com/apache/hadoop) | What it writes in its log when its copies or members fail | Apache-2.0 | [`907ef6c285`](https://github.com/apache/hadoop/tree/907ef6c2858dc42d83cc228d13409830a7d7b163) | 3,101 | 25 MB |
| [apache/ozone](https://github.com/apache/ozone) | What it writes in its log when its copies or members fail | Apache-2.0 | [`fd150dc961`](https://github.com/apache/ozone/tree/fd150dc9614c422df1927b5441ce370aac60d2b3) | 2,277 | 16 MB |
| [apache/druid](https://github.com/apache/druid) | What it writes in its log when its copies or members fail | Apache-2.0 | [`189bf83866`](https://github.com/apache/druid/tree/189bf838665e2932205ce042228b8727982b3c75) | 1,385 | 9 MB |
| [apache/pinot](https://github.com/apache/pinot) | What it writes in its log when its copies or members fail | Apache-2.0 | [`3344b95d3d`](https://github.com/apache/pinot/tree/3344b95d3dc5c5183078cb35d675abd222ff1495) | 1,395 | 13 MB |
| [apache/rocketmq](https://github.com/apache/rocketmq) | What it writes in its log when its copies or members fail | Apache-2.0 | [`d8cd820487`](https://github.com/apache/rocketmq/tree/d8cd820487930c00bef1f6601bf112c7e5f35db1) | 377 | 4 MB |
| [apache/activemq-artemis](https://github.com/apache/activemq-artemis) | What it writes in its log when its copies or members fail | Apache-2.0 | [`6bcdb8cb7f`](https://github.com/apache/activemq-artemis/tree/6bcdb8cb7f279bb3836997149037fa4c3e830a5e) | 673 | 6 MB |
| [apache/bookkeeper](https://github.com/apache/bookkeeper) | What it writes in its log when its copies or members fail | Apache-2.0 | [`3ada867191`](https://github.com/apache/bookkeeper/tree/3ada86719108bcc0400711f4220c9fc1fc9307fe) | 602 | 5 MB |
| [apache/doris](https://github.com/apache/doris) | What it writes in its log when its copies or members fail | Apache-2.0 | [`c67aa4f3ca`](https://github.com/apache/doris/tree/c67aa4f3ca029d3597d610b5c68bda7cdca10d03) | 4,748 | 35 MB |
| [valkey-io/valkey](https://github.com/valkey-io/valkey) | What it writes in its log when its copies or members fail | BSD-3-Clause | [`dda9128cfd`](https://github.com/valkey-io/valkey/tree/dda9128cfd7cc3be733dd3a9178cc0ddf925c4bd) | 142 | 8 MB |
| [corosync/corosync](https://github.com/corosync/corosync) | What it writes in its log when its copies or members fail | BSD-3-Clause | [`fdfc5d5576`](https://github.com/corosync/corosync/tree/fdfc5d557623104bb4112e932ff5ee02bce5c292) | 31 | 1 MB |
| [EnterpriseDB/repmgr](https://github.com/EnterpriseDB/repmgr) | What it writes in its log when its copies or members fail | GPL-3.0 | [`dbfaed3fb5`](https://github.com/EnterpriseDB/repmgr/tree/dbfaed3fb586b98d36b45139ea3c67851616fbe0) | 21 | 1 MB |
| [hapostgres/pg_auto_failover](https://github.com/hapostgres/pg_auto_failover) | What it writes in its log when its copies or members fail | PostgreSQL | [`ac4ee0cb99`](https://github.com/hapostgres/pg_auto_failover/tree/ac4ee0cb996bd30ffa613a62c2abecfba5b0c5e9) | 71 | 2 MB |
| [sysown/proxysql](https://github.com/sysown/proxysql) | What it writes in its log when its copies or members fail | GPL-3.0 | [`e856522b4e`](https://github.com/sysown/proxysql/tree/e856522b4e1939831112be39970117c27cc7b8fd) | 149 | 8 MB |
| [postgres/postgres](https://github.com/postgres/postgres) | What it writes in its log when its copies or members fail | PostgreSQL | [`bd97ae1a9c`](https://github.com/postgres/postgres/tree/bd97ae1a9c2a3ac788eeb2c432009e1501f29af4) | 68 | 4 MB |
| [gluster/glusterfs](https://github.com/gluster/glusterfs) | What it writes in its log when its copies or members fail | LGPL-3.0 | [`8bed9a24f5`](https://github.com/gluster/glusterfs/tree/8bed9a24f5ee2fed2cd76c5d2be8a6c11de4a88d) | 290 | 12 MB |
| [proxmox/pve-ha-manager](https://github.com/proxmox/pve-ha-manager) | What the high availability of Proxmox says | AGPL-3.0 | [`c86bca477f`](https://github.com/proxmox/pve-ha-manager/tree/c86bca477f4e10763c470526ca33f8e2d656593b) | 42 | 450 KB |

## Devices and storage

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [openbmc/bmcweb](https://github.com/openbmc/bmcweb) | What the controller of a server reports: only the messages of OpenBMC, because those of DMTF have no clear license | Apache-2.0 | [`32e9a374b9`](https://github.com/openbmc/bmcweb/tree/32e9a374b9d60985e2a5eca54a4265b340cc2675) | 1 | 75 KB |
| [starlingx/fault](https://github.com/starlingx/fault) | The alarms and events of StarlingX, a cloud for telephone networks | Apache-2.0 | [`b408ecd1b7`](https://github.com/starlingx/fault/tree/b408ecd1b7764c6625e1c3f60043573788ed3bf3) | 1 | 166 KB |
| [OpenNMS/opennms](https://github.com/OpenNMS/opennms) | What network and power devices report, in the one line that OpenNMS shows: only about redundancy, lost contact and what expires | AGPL-3.0 | [`abb74c7af9`](https://github.com/OpenNMS/opennms/tree/abb74c7af9dd9ffc2d3082b4fa172d300f8dd730) | 233 | 32 MB |
| [Juniper/healthbot-rules](https://github.com/Juniper/healthbot-rules) | The health of routers of Juniper: only about redundancy, lost contact and what expires | Apache-2.0 | [`7cdda08c5c`](https://github.com/Juniper/healthbot-rules/tree/7cdda08c5cfbe61036a1f3a47554c31ab441bcbb) | 537 | 4 MB |

## Incidents

| Source | What | License | Version | Files | Size |
|---|---|---|---|---|---|
| [status-pages](https://huggingface.co/datasets/APProjects/saas-vendor-status-pages-outages-incidents-daily) | Incidents of the status pages of about 1,100 companies, in the companies' own words | CC-BY-4.0 | e811a89b68 | 1 | 4 MB |
| [world-outages-ledger](https://huggingface.co/datasets/Lilambd/world-outages-ledger) | Incidents of cloud providers since 2019, with their impact | CC-BY-4.0 | db7733ccc2 | 1 | 679 KB |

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
