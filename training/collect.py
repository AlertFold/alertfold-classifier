"""Downloads the public texts that aren't rules: data/raw/{advisories,releases,incidents}.jsonl

What it wrote is kept in the repository, because these sources change every day. Run it
again only to get newer ones. GITHUB_TOKEN is optional and allows more requests.
"""

import io
import json
import os
import urllib.request

import pyarrow.parquet as parquet

from common import ROOT

REPOS = """grafana/grafana prometheus/prometheus traefik/traefik nextcloud/server go-gitea/gitea immich-app/immich
home-assistant/core louislam/uptime-kuma dani-garcia/vaultwarden jellyfin/jellyfin authelia/authelia
paperless-ngx/paperless-ngx pi-hole/pi-hole AdguardTeam/AdGuardHome caddyserver/caddy minio/minio redis/redis
argoproj/argo-cd cert-manager/cert-manager hashicorp/vault restic/restic netbirdio/netbird k3s-io/k3s helm/helm
aquasecurity/trivy crowdsecurity/crowdsec portainer/portainer syncthing/syncthing mattermost/mattermost n8n-io/n8n
keycloak/keycloak etcd-io/etcd containerd/containerd longhorn/longhorn velero-io/velero TwiN/gatus henrygd/beszel
gotify/server binwiederhier/ntfy sonarr/sonarr""".split()
INCIDENTS = ("https://huggingface.co/datasets/WadeHo/global-cloud-incidents/resolve/{}/data/2026-12.parquet")


def get(url: str) -> bytes:
    headers = {"User-Agent": "alertfold-classifier"}
    if "api.github.com" in url and (token := os.environ.get("GITHUB_TOKEN")):
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
        return response.read()


def save(name: str, rows: list[dict]):
    (ROOT / f"data/raw/{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(name, len(rows), flush=True)


rows = []
for month in ("2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"):
    for item in json.loads(get("https://api.github.com/advisories?type=reviewed&per_page=100"
                               f"&published={month}-01..{month}-28")):
        package = (item["vulnerabilities"] or [{}])[0].get("package") or {}
        rows.append({"id": item["ghsa_id"], "cve": item["cve_id"], "severity": item["severity"],
                     "summary": item["summary"], "package": package.get("name"), "ecosystem": package.get("ecosystem"),
                     "fixed": (item["vulnerabilities"] or [{}])[0].get("first_patched_version")})
save("advisories", rows)

rows = []
for repo in REPOS:
    try:
        found = json.loads(get(f"https://api.github.com/repos/{repo}/releases?per_page=8"))
    except urllib.error.HTTPError as error:
        print(repo, error.code)
        continue
    rows += [{"id": f"{repo}@{r['tag_name']}", "repo": repo, "tag": r["tag_name"], "name": r["name"],
              "date": r["published_at"]} for r in found if not r["draft"]]
save("releases", rows)

revision = json.loads(get("https://huggingface.co/api/datasets/WadeHo/global-cloud-incidents"))["sha"]
table = parquet.read_table(io.BytesIO(get(INCIDENTS.format(revision)))).to_pylist()
save("incidents", [{"id": f"{r['provider']}/{r['incident_id']}", "provider": r["provider"], "title": r["title"],
                    "revision": revision} for r in table if r["title"]])
