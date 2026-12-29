# Log Encoder Taxonomy

Locked definitions for `decision_label_v1` and `arbiter_resolution_v1`. Classify from the semantic meaning of the message body—do not blindly trust `[SRC]`, `[SEV]`, or `[SVC]`.

## `domain` (8 classes)

| Domain | When |
|---|---|
| `auth` | Login, logout, SSO, OAuth, JWT, RBAC, permissions, sudo, SSH keys, credential validation. |
| `network` | DNS, TCP/UDP sockets, HTTP/TLS handshakes, load balancers, ingress, firewalls, timeouts, 502/503/504 upstream errors. |
| `database` | SQL/NoSQL queries, connection pools, deadlocks, replication lag, transactions, schema migrations, Redis/cache engines. |
| `storage` | Disk I/O, filesystems, S3/blob buckets, volumes, mount errors, inode/disk-full alerts, backup snapshots. |
| `k8s_infra` | Kubernetes pods, nodes, scheduling, OOMKills, CrashLoopBackOff, container runtime, cloud VM/autoscaling lifecycle. |
| `runtime_app` | Application exceptions, stack traces, null pointers, serialization/parsing errors, business-logic failures, GC pauses. |
| `hardware` | CPU/GPU thermal throttling, ECC memory errors, NIC/RAID/SMART disk hardware faults, kernel panics, power/chassis alerts. |
| `security` | Intrusion detection, brute-force/port-scan alerts, WAF blocks, malware/CVE triggers, certificate expiry/tampering, policy violations. |

### Domain Tie-Breakers

1. If an application throws an exception *caused* by a database deadlock or network timeout, label the underlying subsystem (`database` or `network`), not `runtime_app`.
2. Single failed login or invalid token = `auth`; repeated brute-force, port scan, WAF block, or exploit attempt = `security`.
3. Container OOMKill due to cgroup limit = `k8s_infra`; physical ECC/SMART/NIC/thermal fault = `hardware`.

## `severity_inferred` (4 levels)

| Severity | When |
|---|---|
| `info` | Routine operation, startup/shutdown, normal state transition, successful request. |
| `warn` | Degraded state, retryable transient error, approaching threshold, deprecated usage, single auth failure. |
| `error` | Failed operation, unhandled exception, dropped/user-facing request failure, broken dependency requiring attention. |
| `critical` | Service outage, data loss/corruption risk, OOMKill/crash loop, disk full, active security breach, hardware failure. |

### Severity Tie-Breaker

Retryable transient failures = `warn`; user-facing or terminal failures = `error`; systemic outage, crash loop, or data-loss risk = `critical`.

## `is_noise` (boolean)

| Value | When |
|---|---|
| `true` | Healthchecks (`/healthz`, `/readyz`, `/metrics`), keepalive pings, routine cron/heartbeat ticks, verbose debug/trace chatter with zero incident value. |
| `false` | Anything useful for auditing, debugging, alerting, or root-cause analysis. |
