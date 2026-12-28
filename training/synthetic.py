"""Messages like the ones scripts, cron and small tools send. Written for this project.

Lines are "nature|theme|title|summary". A theme never is in both halves of a split.
"""

import json
from pathlib import Path

TEXT = """
task|backup|Backup failed|pg_dump exited with status 1
task|backup|restic: repository is locked|unable to create lock in backend, already locked by PID 4121
task|backup|No backup of db-1 since yesterday|Last successful run 31h ago
task|backup|borg create finished with warnings|3 files changed while we read them
task|backup|Nightly dump is only 2 KB|Expected about 4 GB. Check the credentials of the dump user
task|cron|logrotate exited with 1|error: skipping /var/log/app.log because parent directory has insecure permissions
task|cron|Cron <root@web-3> /usr/local/bin/clean-tmp|rm: cannot remove '/tmp/cache': Device or resource busy
task|cron|Import of invoices did not finish|Stopped at row 18,204 of 40,000: invalid date
task|cron|Monthly report was not generated|KeyError: 'total'
task|cron|sync-ldap.sh: 12 users skipped|Missing email attribute
task|deploy|Deploy of shop 2.14.0 failed|Health check did not pass in 300s, rolled back to 2.13.9
task|deploy|terraform plan has changes in production|2 to change, 1 to destroy
task|deploy|Build #841 broke on main|cargo test: 3 failed
task|deploy|Migration 0042_add_index did not apply|lock timeout exceeded
task|deploy|Ansible run on db-2 ended with errors|unreachable=0 failed=1
task|expiry|shop.example.com: 6 days left on the certificate|Renew it before January 4
task|expiry|Domain example.org has to be renewed|The registrar will release it in 14 days
task|expiry|acme.sh could not renew *.example.com|DNS record not found
task|expiry|License of the ERP ends next month|Contact the vendor
task|expiry|API token for the mail provider expires on Friday|Create a new one and update the secret
outage|site|shop.example.com does not answer|curl: (7) Failed to connect to port 443
outage|site|Shop is down|HTTP 503 for 3 checks in a row
outage|site|Website returns 502 for everyone|nginx: no live upstreams while connecting to upstream
outage|site|Checkout is completely broken|Every payment fails since 14:02
outage|host|Lost contact with nas-1|100% packet loss, last seen 10 minutes ago
outage|host|web-3 is offline|No ping reply
outage|host|Kernel panic on db-2|Not syncing: Fatal exception. The machine did not reboot
outage|host|Power cut in the office|Router and switch gone
outage|process|postgres is not running on db-1|systemctl is-active: failed
outage|process|Container mailserver exited|Exited (137) 2 minutes ago
outage|process|Redis refuses connections|ECONNREFUSED 10.20.0.31:6379
outage|process|Home Assistant stopped responding|No answer on :8123 for 5m
outage|network|VPN tunnel to Madrid is gone|No handshake since 08:12
outage|network|No internet at the warehouse|WAN link lost, 4G backup did not come up
outage|network|DNS does not resolve anything|SERVFAIL for every query on ns1
outage|network|MQTT broker unreachable|All sensors disconnected
degradation|disk|/var is 91% full on web-3|8.2 GB left
degradation|disk|Disk sdb has 12 reallocated sectors|SMART: Reallocated_Sector_Ct is increasing
degradation|disk|RAID array md0 lost a disk|State: clean, degraded. The data is still available
degradation|disk|Only 5 GB free on the camera server|Recordings will be overwritten sooner
degradation|load|Load average 38 on web-3|8 cores
degradation|load|Swap is being used heavily on db-1|6.1 of 8 GB
degradation|load|OOM killer ended a worker|php-fpm: pool www, 1 of 20 children
degradation|load|GPU at 91 °C|Clocks are being reduced
degradation|slow|Checkout takes 4 seconds|p95 over the last 10 minutes, usually 600 ms
degradation|slow|Slow queries on db-1|37 queries over 5s in the last minute
degradation|slow|Mail queue keeps growing|1,204 messages deferred
degradation|slow|Replica is 9 minutes behind|db-2 follows db-1
degradation|errors|Some requests to the payments API time out|3% in 15 minutes
degradation|errors|Errors went up after 14:00|From 0.1% to 2.4% of requests
degradation|errors|Packet loss to the datacenter|7% in the last hour
degradation|errors|worker restarted 6 times in an hour|It comes back each time
degradation|errors|Search results are stale|The index is 40 minutes old
degradation|errors|One of two uplinks lost|Traffic goes through the other
security|login|New SSH login: root from 203.0.113.7|web-3, publickey
security|login|Admin signed in from a new country|ops-admin, Brazil, Firefox
security|login|400 failed passwords in 5 minutes|sshd on web-3, from 198.51.100.23
security|login|Two-factor was turned off for an administrator|account: ana
security|login|sudo used by deploy on db-1|COMMAND=/bin/bash
security|block|198.51.100.23 blocked for 4h|crowdsecurity/http-probing
security|block|Firewall dropped 12,000 packets from one address|Destination ports 1-1024
security|block|[sshd] banned 203.0.113.99|After 5 attempts
security|block|ModSecurity stopped a request|SQL injection in parameter id
security|change|/etc/passwd was modified|AIDE: checksum differs
security|change|Unknown device on the network|MAC 3c:52:82:11:aa:0f got 10.20.0.9
security|change|New public key in authorized_keys of root|Added at 03:12
security|change|A bucket became public|invoices-prod: AllUsers can read
security|leak|AWS key found in a commit|repo shop, file deploy.sh
security|leak|Token posted in a public channel|It was revoked automatically
security|leak|Infected file in uploads|ClamAV: Win.Trojan.Agent FOUND in invoice.exe
security|leak|Unusual outbound traffic from web-3|14 GB to an address never seen before
vulnerability|image|3 critical CVEs in shop:2.14.0|openssl, curl, glibc
vulnerability|image|Scan of registry finished: 1 high|CVE-2026-1234 in libxml2, fixed in 2.13.6
vulnerability|image|Base image has known vulnerabilities|debian:12, 14 with a fix available
vulnerability|image|grype: High severity match in api|GHSA-xxxx-yyyy-zzzz, tokio 1.38
vulnerability|deps|npm audit: 2 high severity issues|lodash, prototype pollution
vulnerability|deps|cargo audit found RUSTSEC-2026-0012|Use after free in a dependency
vulnerability|deps|Dependency django 4.2.1 is affected by an SQL injection|Upgrade to 4.2.16
vulnerability|deps|Security flaw in the xz version we ship|Severity: critical
vulnerability|config|Server still accepts TLS 1.0|testssl: grade capped to B
vulnerability|config|Container runs as root|kube-bench 5.2.6 FAIL
vulnerability|config|Open redirect in /login|Found by the weekly ZAP scan
vulnerability|config|Default password still set on the printer|Weekly audit
update|new|Nextcloud 31.0.4 is available|You have 31.0.2
update|new|New image for vaultwarden/server|latest: sha256:88ab
update|new|14 packages can be upgraded on web-3|apt list --upgradable
update|new|Proxmox VE 9.2 has been released|Release notes inside
update|new|Firmware 7.4.1 ready for the access points|Install when convenient
update|new|Your version of Grafana is two releases behind|12.1 → 12.3
update|new|postgres 18.2 → 18.3|Minor release
update|done|traefik updated from 3.5.0 to 3.5.1|web-3
update|done|unattended-upgrades installed 6 packages|A restart is needed for the new kernel
update|done|Watchtower: 2 containers were recreated|gitea, immich
update|done|web-3 now runs Debian 13|do-release-upgrade finished
update|done|Plugin updates applied|WordPress: 4 plugins
"""

rows = []
for number, line in enumerate(TEXT.strip().splitlines(), 1):
    nature, theme, title, summary = line.split("|")
    rows.append({"id": f"synthetic-{number}", "source": "synthetic", "group": f"{nature}/{theme}",
                 "title": title, "summary": summary, "severity": None, "nature": nature, "also": None})


def save(path: Path) -> int:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return len(rows)
