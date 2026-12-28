# Kinds of alerts

The next labels say more than the nature: one of these 22 kinds. 20 of them belong to one of
AlertFold's six natures, and the probability of a nature is the sum of its kinds.

`success` and `other` belong to none. Their sum is the probability of `none`, which a model
trained with these kinds has to give next to the six natures: the seven add up to 1. The six are
never scaled up to hide it. When `none` is the most probable, the alert has no nature, instead of
the best of six that don't fit.

Nothing is labeled with this guide yet. Today's labels follow [LABELING.md](LABELING.md).

One kind per alert, from what its text says. The source, the severity and the query are not
used: the model doesn't always have them.

| Nature | Kind | When | Example |
|---|---|---|---|
| `outage` | `down` | A service, server, instance or device isn't running, or does nothing of its work | db-1 is down |
| `outage` | `unreachable` | It may be running, but the network, DNS, a VPN or a link doesn't get there | No route to backup-1 through the VPN |
| `outage` | `no-data` | The monitoring's own data stopped arriving: metrics, logs or checks. Nobody knows how it is | No metrics from app-2 for 10 minutes |
| `degradation` | `capacity` | Something limited is running out or is full: disk, memory, connections, quota, addresses | Disk of db-1 is 93% full |
| `degradation` | `slow` | It answers late or can't keep up: latency, load, queues, lag | Replica of db-1 is 12 minutes behind |
| `degradation` | `errors` | Part of the work fails, or it restarts, crashes or changes state again and again | 7% of requests to app-1 fail |
| `degradation` | `redundancy` | The service works with fewer copies, members or paths than it should | 2 of 3 replicas of the shop are ready |
| `degradation` | `hardware` | A physical part fails or is out of its range: disk, RAID, fan, power, temperature, battery | Disk 3 of backup-1 has bad sectors |
| `security` | `attack` | Somebody tries to get in or do damage, whether or not it was blocked | 198.51.100.23 blocked after 40 failed logins |
| `security` | `intrusion` | Signs that somebody is already inside: malware, a stolen session, commands an attacker would run | Unknown program reads the passwords of app-1 |
| `security` | `sensitive-change` | A change that weakens the protection or gives access, or a secret that got out | Two-factor login turned off for an administrator |
| `vulnerability` | `software-flaw` | A known flaw in a program, package or image, that nobody has used yet | CVE-2026-1234 in openssl on app-2 |
| `vulnerability` | `misconfiguration` | An unsafe setting that nobody has used yet: open port, weak encryption, too many permissions | The database of db-1 accepts connections from the internet |
| `update` | `available` | A new version can be installed | Grafana 13.4.1 is available |
| `update` | `installed` | A new version was installed | app-1 was updated to 2.8.0 |
| `update` | `end-of-support` | The version in use stops getting fixes, or already did | Debian 11 on app-2 has no more support |
| `task` | `job-failed` | Work that runs by itself failed, or didn't run: backup, copy, synchronization, cleanup | Backup of db-1 failed: the repository is locked |
| `task` | `deploy-failed` | A build, deployment, update or change of configuration failed | Build 512 of the shop failed |
| `task` | `deadline` | Something expires on a date, or expired: certificate, domain, license, password | The certificate of example.com expires in 7 days |
| `task` | `action-needed` | Somebody has to do or decide something, and nothing failed: restart, approval, cost, cleaning up | app-1 needs a restart to use the new kernel |
| none | `success` | Work finished well | Backup of db-1 finished in 12 minutes |
| none | `other` | Nothing happened, or the text doesn't say what: tests, notices, planned maintenance, names without meaning | This is a test message |

## Doubts

### In general

1. What the text says happened, not what may have caused it or may come after.
2. When two fit, the more concrete one: "db-1 is down, its disk is full" is `down`, because that
   is what happened. "The disk of db-1 is full" is `capacity`.
3. "It is back", "resolved": the kind of the problem that ended. `success` is only for work that
   finished well without a problem before.
4. A rule or detection is labeled as the alert that it sends.
5. A text that only has a number, a port or a sensor, without what is wrong, is `other`.

### Down, unreachable or worse than usual

6. One node or replica that is down is `down`: that instance is. "Fewer than wanted" is
   `redundancy`, as long as the service works. Without a majority, or with two leaders, it is `down`.
7. "Doesn't answer" is `down`. It is `unreachable` if the text speaks of the network: route, DNS,
   link, tunnel, port of a switch, lost packets. Several hosts at once don't prove that it is the
   network: "all servers of the shop are down" is `down`.
8. Metrics, logs or checks that are absent or stale are `no-data`, although the cause may be that
   it is down. Data of the service itself that is late, such as a search index or a cache, is `slow`.
9. If a whole operation fails, it is `down`, although the rest of the service works: "every payment
   fails", "100% of writes to storage fail". If part of it still works, it is `errors`: "some",
   "many", or a failure rate below 100%.
10. An incident that only says "issues", "disruption" or "partial outage" is `errors`. "Outage" or
    "unavailable" is `down`.
11. Without memory is `capacity`, also when the system stopped a program because of it. Restarting
    again and again is `errors`.
12. High use of processor or load is `slow`. A quota or a limit of requests is `capacity`.
13. A broken disk, RAID or power supply is `hardware`, although it is also lost redundancy. So is
    running on battery.
14. A database replica that is late is `slow`. One that stopped copying is `redundancy`.

### Security and vulnerability

15. Did somebody do something? Then it is `security`. Is there only a weakness? Then it is
    `vulnerability`.
16. `attack` is from outside or didn't work. `intrusion` is inside: something that runs, reads or
    connects where it shouldn't. An unusual login that worked is `intrusion`.
17. Failed logins are `attack` only if the text speaks of an attack, or of somebody who tries again
    and again. Otherwise rule 9 decides: a rate below 100% is `errors`, and if nobody can log in it
    is `down`.
18. A new version that fixes a CVE is `software-flaw` if the text is about the CVE, and
    `available` if it is about the version.
19. Somebody opened a port or turned a protection off: `sensitive-change`. It was found open or
    turned off: `misconfiguration`.

### Updates and tasks

20. A failed update is `deploy-failed`, not `installed`. So is a configuration that didn't load,
    because the old one still works.
21. A backup that is too old didn't run: `job-failed`. So is a failed renewal of a certificate.
22. A certificate that was revoked or isn't valid is `deadline`, although no date is given.
23. Costs, and servers that are hardly used, are `action-needed`.
24. Planned maintenance is `other`: nothing is wrong, and nobody has to do anything.
25. A version without support is `end-of-support`, also if the text says that it is a risk. With a
    concrete flaw it is `software-flaw`.
