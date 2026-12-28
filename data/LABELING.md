# How alerts are labeled

One nature per alert, from what its text says. The source, the severity and the query are
not used: the model doesn't always have them. The rules follow what AlertFold's sources do.

| Nature | When |
|---|---|
| `outage` | Something is down, missing or unreachable, or doesn't do its work at all |
| `degradation` | It works, but worse than it should or at risk: load, latency, errors, lag, restarts, a full or failing disk, lost redundancy |
| `security` | Somebody attacked, got in, was blocked, changed what they shouldn't, or a secret leaked |
| `vulnerability` | A known weakness in software or its configuration, that nobody has used yet |
| `update` | A new version is available or was installed |
| `task` | A job, backup, build, deployment or synchronization failed or didn't run, or somebody has to do something by a date: certificates, domains, licenses |

## Doubts

1. One replica or node down is an `outage`: that instance is down. "Fewer replicas than
   wanted" is `degradation`: the service still works.
2. A certificate that expires, or expired, is a `task`. So is a failed renewal.
3. A failed update or deployment is a `task`, not an `update`.
4. A configuration that failed to load is a `task`: the old one still works.
5. A rate of errors is `degradation`, even of authentication, unless the text speaks of an
   attack. "Everything fails" is an `outage`.
6. Between two that fit, the one that says who should look at it first. If that doesn't
   decide it either, `also` has the other one, and both count in the lenient score.
