"""Downloads the public rules to data/raw, each from a fixed commit, and checks them.

The other files there can't be downloaded again as they were, so they are in the repository.
"""

import hashlib
import urllib.request

from common import ROOT

APA = "samber/awesome-prometheus-alerts/3848ff456f0b1e9c6cf911249f706b07f4d80961"
KUBE = "prometheus-operator/kube-prometheus/54a465834112664de359c82a1c5d117a580dc97e"
FALCO = "falcosecurity/rules/e7b066bfbc8d81226ca5fa3e95ffd4dee38a2428"
FILES = {
    "awesome-prometheus-alerts.yml": (f"{APA}/_data/rules.yml", "d3fd259b13b9bdcc71e73dbbfc9867907e7e3890cb2d835a56401f74d73ad393"),
    "falco-incubating.yaml": (f"{FALCO}/rules/falco-incubating_rules.yaml", "b384d16416ff610ca5672151e078fc62e7ea8d79f58d9851215a9d3d99e2e3b6"),
    "falco-sandbox.yaml": (f"{FALCO}/rules/falco-sandbox_rules.yaml", "f05ad34f07c43930932ea6dd84c08a37bc8e5ba9f88901ca091ff1b52b3f33d3"),
    "falco.yaml": (f"{FALCO}/rules/falco_rules.yaml", "30a1a60263ab97650c851011468da03b17fc0096a7cfa3b6686eba5de73b865b"),
    "kp-alertmanager.yaml": (f"{KUBE}/manifests/alertmanager-prometheusRule.yaml", "e6e608b101f955363cf6776c713eccc83558b02db717b23bd29e0a9881e2335a"),
    "kp-grafana.yaml": (f"{KUBE}/manifests/grafana-prometheusRule.yaml", "e517625288a4724a060e96e5fc068b69435c2d0e969d6a0aa026b02fb842badc"),
    "kp-kubePrometheus.yaml": (f"{KUBE}/manifests/kubePrometheus-prometheusRule.yaml", "5bf4529862bf908953a6331c926d9a21435a69b0946187bbf40fcb17e62231c6"),
    "kp-kubeStateMetrics.yaml": (f"{KUBE}/manifests/kubeStateMetrics-prometheusRule.yaml", "1a3d17660ce6ae308fa5171ce905a927a3f23e3f47feaf76384c03b230a9cbb8"),
    "kp-kubernetesControlPlane.yaml": (f"{KUBE}/manifests/kubernetesControlPlane-prometheusRule.yaml", "91de56b81c6af58bb90cfaa0dad197aa439279547087fcc4e35a834f3a15d93f"),
    "kp-nodeExporter.yaml": (f"{KUBE}/manifests/nodeExporter-prometheusRule.yaml", "01bcaf06512e6add52776d7f339e76dd41179411fc82e571daaf71d6bf433164"),
    "kp-prometheus.yaml": (f"{KUBE}/manifests/prometheus-prometheusRule.yaml", "0767f29e2fe8d7144aa565ae058736180712038fbad04b9518c91466b05cd554"),
    "kp-prometheusOperator.yaml": (f"{KUBE}/manifests/prometheusOperator-prometheusRule.yaml", "d5374305b500052f5a88261666dd86dbb46b3dfed9d5973e3e5ece1e4c9d6d29"),
}

if __name__ == "__main__":
    for name, (path, digest) in FILES.items():
        target = ROOT / "data/raw" / name
        if not target.exists():
            with urllib.request.urlopen(f"https://raw.githubusercontent.com/{path}", timeout=60) as response:
                target.write_bytes(response.read())
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{target} is not the file that the model learned from")
        print(name)
