"""uv run python -m unittest discover training"""

import ast
import json
import re
import tempfile
import unittest
from pathlib import Path

import gather
from release_notes import first_words
from fill import APPS, WORDS, fill, one_branch, unfilled, values
from formats import FORMATS, MOST, TODAY, tools, variations, written
from gather import MAIL, WANTED, assigned, calls, clean, english, events, failures, falco, go_text, logs, message, parameters, percona, rule_texts, same, says, strimzi, value, yunohost
from common import ROOT
from raw import SOURCES
from rough import ALL, KINDS, kind

YAML_AFTER = """
groups:
- name: shop
  rules:
  - alert: First
    expr: up == 0
    annotations:
      summary: The first summary
      description: Instances within the shop cluster have
        different configurations.
  - alert: Second
    annotations: {summary: The second summary}
"""
YAML_BEFORE = """
- annotations:
    summary: The first summary
  alert: First
- annotations:
    summary: The second summary
  alert: Second
"""
TEMPLATE = """
rules:
{{- if .Values.enabled }}
- annotations:
    summary: The first summary
    description: It goes on
      in the next line.
  alert: First
{{- end }}
- alert: Second
  annotations:
    description: 'It''s the second'
"""
JSONNET = """
{ prometheusAlerts+:: { groups+: [ { name: 'shop', rules: [
  {
    expr: 'a{job="x"} > 1',
    annotations: {
      description: 'Pod {{ $labels.pod }} is ' +
                   'crashing.',
      summary: 'The first summary',
    },
    alert: 'First',
  },
  {
    alert: 'Second',
    annotations: {
      description: |||
        A brace } inside of a text.
      ||| % $._config,
      summary: "The second summary",
    },
  },
  // alert: 'Not one',
  { alert: 'Third', expr: 'up', annotations: { summary: 'No description: see alert: First' } },
  { record: 'shop:up', help: 'for alert: Third' },
] } ] } }
"""


class Rules(unittest.TestCase):
    def test_annotations_after_and_a_text_of_two_lines(self):
        self.assertEqual(list(rule_texts("a.yaml", YAML_AFTER)), [
            ("First", "The first summary", "Instances within the shop cluster have different configurations."), ("Second", "The second summary", "")])

    def test_annotations_before(self):
        self.assertEqual(list(rule_texts("a.yaml", YAML_BEFORE)), [("First", "The first summary", ""), ("Second", "The second summary", "")])

    def test_template_that_is_not_yaml(self):
        self.assertEqual(list(rule_texts("a.yaml", TEMPLATE)), [
            ("First", "The first summary", "It goes on in the next line."), ("Second", "", "It's the second")])

    def test_jsonnet_in_both_orders(self):
        found = [tuple(" ".join(text.split()) for text in rule) for rule in rule_texts("a.libsonnet", JSONNET)]
        self.assertEqual(found, [("First", "The first summary", "Pod {{ $labels.pod }} is crashing."),
                                 ("Second", "The second summary", "A brace } inside of a text."), ("Third", "No description: see alert: First", "")])

    def test_jsonnet_in_parentheses_and_variables(self):
        self.assertEqual(value("{ description: (\n  'Disk of {{ $labels.node }} ' +\n  'is full.'\n ) % $._config }", "description", style="jsonnet"),
                         "Disk of {{ $labels.node }} is full.")
        self.assertEqual(value("{ alert: name, message: message }", "alert", "message", style="jsonnet"), "")

    def test_jsonnet_comments_and_hidden_fields(self):
        self.assertEqual(list(rule_texts("a.libsonnet", "{ # alert: 'Fake'\n  annotations: { summary: 'Not an alert' },\n}")), [])
        self.assertEqual(list(rule_texts("a.libsonnet", "{ alert:: name, alert: 'Real', annotations: { summary:: text, summary: 'It is down' } }")), [("Real", "It is down", "")])

    def test_template_rule_without_summary(self):
        text = "rules:\n{{- if .a }}\n- alert: First\n  expr: up\n{{- end }}\n{{- if .b }}\n  - alert: Second\n    annotations:\n      summary: The second summary\n{{- end }}\n"
        self.assertEqual(list(rule_texts("a.yaml", text)), [("First", "", ""), ("Second", "The second summary", "")])

    def test_page_of_documentation(self):
        self.assertEqual(list(rule_texts("a.md", f"# Rules\n```yaml{YAML_BEFORE}```\nMore")), [("First", "The first summary", ""), ("Second", "The second summary", "")])


class Fill(unittest.TestCase):
    def test_no_placeholder_is_left(self):
        for text in ("{{`Pod {{ $labels.pod }} is down`}}", "Interface {#IFNAME} of {HOST.NAME} down", 'Job "%(name)s" failed', "${label:node} is slow"):
            self.assertFalse(unfilled(fill(text)), fill(text))
        host, _, again = fill("{{ $labels.instance }} is {{ $labels.instance }}").partition(" is ")
        self.assertEqual(host, again)

    def test_the_value_fits_the_name(self):
        for group, names in {"usage": ["usage", "cpu_usage", "disk_usage", "disk_percentage", "memUsage"], "host": ["instance", "db_host", "HOST.NAME", "nodename"],
                            "port": ["value", "db_port", "load_average", "error_count", "ITEM.LASTVALUE"], "error": ["db_error", "message"],
                            "device": ["device", "disk"], "interface": ["IFNAME", "nic"], "age": ["age", "uptime"]}.items():
            for name in names:
                self.assertIs(values(name), WORDS[group], name)
        for name in ("image", "package", "panic", "export", "report"):
            self.assertIs(values(name), APPS, name)

    def test_placeholders_from_start_to_end(self):
        for text, group in {"{HOST.NAME}": "host", "{HOST.NAME1}": "host", "{HOST.CONN}": "host", "{NODE.NAME}": "host", "{{ .Value }}": "value", "{#SNMPVALUE}": "value",
                            "{ITEM.LASTVALUE1}": "value", "{{ $labels.disk_usage }}": "usage", "<%= p('shop.scrape_error.evaluation_time') %>": "duration",
                            "%(alertsCriticalRequestErrors)s": "value", "{$VOLUME.FREE.ERR}": "value", "{$DATABASE}": "database", "{$NOMINAL_VOLTAGE}": "value", "{$NTP_IP}": "ip", "{$CLUSTER.NAME}": "cluster", "%(alertMessage)s": "error", '{{ index $labels "instance" }}': "host"}.items():
            self.assertIn(fill(text), WORDS[group], text)

    def test_functions_are_not_names(self):
        for text in ("{{ $value | humanize }}", "{{ $value | humanize1024 }}", '{{ printf "%.2f" $value }}'):
            self.assertRegex(fill(text), r"^\d+$")

    def test_percent_signs(self):
        self.assertEqual(fill("50%%s and %s 7%%"), "50%s and 7%")

    def test_commands_stay(self):
        self.assertTrue(unfilled(fill(parameters("Fan $1 on {HOST.NAME} not redundant"))))
        self.assertTrue(unfilled(fill("{?last(//pve.cluster.vms.total)} machines on {HOST.NAME}")))
        for text in ("Costs went up $5 today", "Costs are over $5.00", "The new plan costs $9/month"):
            self.assertEqual(fill(text), text)
            self.assertFalse(unfilled(text), text)
        self.assertTrue(unfilled(fill('AP {{ITEM.VALUE}.regsub("(.*)", \\1)} left')))
        text = 'Set $LD_PRELOAD and {"error": 1}'
        self.assertEqual(fill(text), text)
        self.assertFalse(unfilled(text))


class Clean(unittest.TestCase):
    def test_english(self):
        for text in ("Do not restart; do check the logs", "Pod will die if you do not raise the limit", "Backup window 02:00 EST to 03:00 EST failed", "Temperature sensor in Montréal has a problem"):
            self.assertTrue(english(text), text)
        for text in ("Temperatura da bateria em app-1 está acima de 40", "Каждый trap создаёт проблему", "Le disque de la base est plein sur les serveurs", "Bateria desconhecida edge-1", "Placa com problema"):
            self.assertFalse(english(text), text)

    def test_names_of_servers_stay_as_they_are(self):
        self.assertEqual(clean("app-1 is down", ""), "app-1 is down")
        self.assertEqual(clean("This alert is triggered when a disk is full", ""), "A disk is full")

    def test_quotes(self):
        self.assertEqual(value("summary: 'It''s full: C:\\data\\'", "summary"), "It's full: C:\\data\\")
        self.assertEqual(value("summary: \"it''s\"", "summary"), "it''s")
        self.assertEqual(value('summary: "High CPU"', "summary", style="conf"), "High CPU")
        self.assertEqual(value(r'summary: "Disk \"data\" is full"', "summary", style="conf"), 'Disk "data" is full')
        self.assertEqual(value("summary: 'It''s full'", "summary", style="conf"), "It's full")
        self.assertEqual(value("summary: 'disk' is full", "summary", style="conf"), "'disk' is full")
        self.assertEqual(value(r'{ summary: "C:\\new" }', "summary", style="jsonnet"), r"C:\new")
        self.assertEqual(value("{ summary: 'It\\'s full' }", "summary", style="jsonnet"), "It's full")

    def test_the_same_template_is_the_same_alert(self):
        one, other, third = (same(clean(text, None), "") for text in (
            "Job {{ $labels.job }} on {{ $labels.instance }} is slow", "Job {{ $labels.name }} on {{$labels.node}} is slow", "Job {{ $labels.job }} on {{ $labels.instance }} is down"))
        self.assertEqual(one, other)
        self.assertEqual(same(clean("Disk {{ $labels.foo }}% full", None), ""), same(clean("Disk {{ $labels.disk_usage }}% full", None), ""))
        self.assertNotEqual(one, third)

    def test_every_kind_of_the_guide_is_counted(self):
        self.assertEqual(len(ALL), 22)
        for name, nature, _ in KINDS:
            self.assertEqual(ALL[name], nature, name)

    def test_empty_summary_gives_way(self):
        self.assertEqual(value('  summary: ""\n  description: It is down', "summary", "description"), "It is down")

    def test_kinds(self):
        ban = "The IP 198.51.100.23 has just been banned by Fail2Ban after 7 attempts against sshd"
        self.assertEqual(kind({"source": "fail2ban/fail2ban", "title": "[Fail2Ban] sshd: banned 198.51.100.23 from edge-1", "summary": ban}), ("attack", "security"))
        self.assertEqual(kind({"source": "fail2ban/fail2ban", "title": "[Fail2Ban] sshd: stopped on edge-1", "summary": "The jail sshd has been stopped."}), ("other", "none"))
        for title, wanted in {"PortScan": "attack", "FailedLogin": "attack", "DDoS on edge-1": "attack", "MFADisabled": "sensitive-change"}.items():
            self.assertEqual(kind({"title": title, "summary": "", "source": "crowdsecurity/hub"})[0], wanted, title)
        self.assertEqual(kind({"title": "Certificate expires in 7 days", "summary": "", "source": ""})[0], "deadline")


class Formats(unittest.TestCase):
    def test_every_piece_has_to_be_in_the_code(self):
        code = "$mail->subject(\"Coolify: Backup successfully done for {$this->database->name}\");"
        self.assertTrue(written("Coolify: Backup successfully done for {database}", code))
        self.assertFalse(written("Coolify: Backup finished for {database}", code))
        self.assertTrue(written("Job ID: {job} Pruning failed: {error}", "Job ID:   {{jobname}}\nDatastore: {{store}}\n\nPruning failed: {{error}}"))

    def test_certificates_of_the_same_server(self):
        for title, _ in variations(["", "[{url}] certificate {domain} will expire", ""][1:]):
            self.assertRegex(title, r"^\[https://([\w.]+)\] certificate \1 will")

    def test_variations(self):
        for *_, format in tools():
            made = variations(format)
            self.assertEqual(made, variations(format))
            self.assertEqual(len({tuple(texts) for texts in made}), len(made))
            self.assertLessEqual(len(made), MOST)
            self.assertNotRegex(" ".join(made[0]), r"[{}]|  ")

    def test_values_that_go_together(self):
        for name, group in FORMATS["values"].items():
            if isinstance(group, dict):
                self.assertEqual(len({len(some) for some in group.values()}), 1, name)

        def hours(text):
            return sum(int(n) * {"d": 24, "h": 1, "m": 1 / 60}[unit] for n, unit in re.findall(r"(\d+)([dhm])", text))

        values = FORMATS["values"]
        for old, limit in zip(values["snapshot"]["old"], values["snapshot"]["limit"]):
            self.assertGreater(hours(old), hours(limit))
        for end in values["os"]["end"] + values["java"]["end"]:
            self.assertGreater(end, TODAY.isoformat())

    def test_message_of_python(self):
        for code, wanted in {"f'User {user.name} has not signed in for {days_since} days.'": "User {{ user.name }} has not signed in for {{ count }} days.",
                             "f'{len(keys)} keys in ' + 'use'": "{{ count }} keys in use", "f'Open: {\", \".join(ports)}'": "Open: {{ ports }}"}.items():
            self.assertEqual(message(ast.parse(code, mode="eval").body), wanted)
        self.assertEqual(message(ast.parse("'%s failed after %d days' % (host, days)", mode="eval").body), "{{ host }} failed after {{ count }} days")
        self.assertRegex(fill("Open: {{ ports }}"), r"^Open: \d+$")

    def test_events_of_kubernetes(self):
        code = '''package x
import (
	"example.com/shop/pkg/events"
	other "example.com/shop/pkg/names"
)
// r.Event(pod, "Warning", "Hidden", "Nobody sends this one")
/* r.Event(pod, "Warning", "Hidden",
   "Nor this one") */
func other() { message := "Not this one here" }
func mount(pod *Pod) {
	r.Eventf(pod, v1.EventTypeWarning, events.FailedMount, "Unable to mount %q of %s, retry %d: %v", volume, pod.Name, tries, err)
	message := fmt.Sprintf("Backup of %s completed (%s)",
		cluster.Name, getSize(disk))
	r.Event(cluster, "Normal", "Completed", message)
	r.Event(cluster, corev1.EventTypeWarning, other.FailedMount, "Look at https://example.com/mount for more")
	r.Event(cluster, corev1.EventTypeWarning, "Unknown", err.Error())
	r.Eventf(pod, "Warning", "Failed Mount", "The real message for %s", pod.Name)
	r.Event(pod, "Warning", "Two words", "Evicted")
	r.Event(pod, "Warning", "BadValue", "Mismatching checksum for a pod")
	log.Warnf("Not an event %s", pod)
}
'''
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "a.go").write_text(code)
            for package, reason in (("events", "FailedMountVolume"), ("names", "SomethingElse")):
                (Path(folder) / "pkg" / package).mkdir(parents=True)
                (Path(folder) / "pkg" / package / "a.go").write_text(f'package {package}\nconst FailedMount = "{reason}"\n' if package == "names" else f'package {package}\nconst (\n\tFailedMount = "{reason}"\n)\n')
            (Path(folder) / "a_test.go").write_text(code)
            self.assertEqual(list(events(Path(folder))), [
                ("FailedMountVolume", "Unable to mount {{ volume }} of {{ pod }}, retry {{ count }}: {{ err }}"),
                ("Completed", "Backup of {{ cluster }} completed ({{ getSize }})"),
                ("SomethingElse", "Look at https://example.com/mount for more"),
                ("Failed Mount", "The real message for {{ pod }}"), ("Two words", "Evicted")])

    def test_logs_of_a_server(self):
        code = '''package x
func run() {
	s.Warnf("Stream '%s > %s' has %d messages", acc, stream, count)
	// s.Warnf("Nobody logs this one")
	lg.Warn("failed to send the snapshot", zap.String("to", id), zap.Error(err))
	lg.Warn(name, zap.Error(err))
	lg.Warn("disk 100%done", zap.String("host", "a"))
	s.Warnf("Drift of %s vs %s", friendlyBytes(total), friendlyBytes(local))
	pkgerrors.Warnf("Server exited after %s", err)
	fs.warn("Partial cache: index %d is less than %d", index, size)
	fs.rateLimitWarn("Vote of %q took %v", peer, took)
	return fmt.Errorf("not in the log %v", err)
}
func (fs *store) warn(format string, args ...any) {
}
func (fs *store) rateLimitWarn(format string, args ...any) {
}
'''
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "a.go").write_text(code)
            # The warn() of another package is another one.
            (Path(folder) / "other").mkdir()
            (Path(folder) / "other/b.go").write_text('package other\nfunc run() {\n\tlg.warn("disk is 50%done", "host", host)\n}\n')
            self.assertEqual(sorted(logs(Path(folder))), sorted([("Stream '{{ acc }} > {{ stream }}' has {{ count }} messages", ""), ("failed to send the snapshot: {{ error }}", ""), ("disk 100%done", ""), ("Drift of {{ bytes }} vs {{ bytes_again2 }}", ""),
                ("Server exited after {{ err }}", ""), ("Partial cache: index {{ lesser }} is less than {{ greater }}", ""), ("Vote of {{ peer }} took {{ duration }}", ""), ("disk is 50%done", "")]))
        for text, wanted in {"took %.3fs": "took {{ count }}s", "failed after %v attempts": "failed after {{ count }} attempts", "retry after %v": "retry after {{ duration }}", "took %s ms": "took {{ count }} ms", "after %v bytes": "after {{ count }} bytes"}.items():
            self.assertEqual(gather.written(text, ["some"]), wanted)
        for given, wanted in {"errCount": "{{ errCount }}", "retryCount": "{{ retryCount }}", "err": "{{ err }}", "dialErr": "{{ dialErr }}", "error_msg": "{{ error_msg }}", "elapsed": "{{ duration }}"}.items():
            self.assertIn(gather.written("stopped after %v", [given]), (f"stopped after {wanted}", "stopped after {{ count }}" if "Count" in given else ""))
        self.assertEqual(len(set(re.findall("[\\d.]+ [MG]iB", fill("Drift of {{ bytes }} vs {{ bytes_again2 }}", "x")))), 2)

    def test_warnings_of_strimzi(self):
        code = '''class X {
    void run() {
        LOGGER.warnCr(reconciliation, "Pod {} will be rolled, due to error: {}", podName, e.getMessage());
        // LOGGER.warnCr(reconciliation, "Nobody logs this one");
        /* LOGGER.errorCr(reconciliation, "Nor this one here"); */
        String help = "Use LOGGER.warnCr(reconciliation, 'like this one')";
        LOGGER.warnCr(reconciliation, "At 100% on {} and {}", items.get(0), items.get(1));
        LOGGER.warnCr(reconciliation, "Copy of {} is 100%done with 50%s errors", podName);
        LOGGER.debugCr(reconciliation, "Nobody has to know this {}", podName);
        conditions.add(StatusUtils.buildWarningCondition("DiskFull", "The disk is 95%s full"));
        conditions.add(StatusUtils.buildWarningCondition("KafkaStorage", "A cluster with a single node " +
            "will lose data after a restart."));
    }
}
'''
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "X.java").write_text(code)
            self.assertEqual(list(strimzi(Path(folder))), [("Pod {{ podName }} will be rolled, due to error: {{ error }}", ""), ("At 100% on {{ get }} and {{ get_again2 }}", ""), ("Copy of {{ podName }} is 100%done with 50%%s errors", ""), ("DiskFull", "The disk is 95%%s full"), ("KafkaStorage", "A cluster with a single node will lose data after a restart.")])
        self.assertEqual(fill("is 100%done with 50%%s errors", "x"), "is 100%done with 50%s errors")

    def test_texts_of_go(self):
        for code, wanted in (('fmt.Sprintf("a %s", foo(bar', ""), ('fmt.Sprintf("failed: %s", err) + "!"', ""), ('errors.New("disk full")', ""), ('strings.TrimPrefix(msg, "err: ")', ""),
                             ('"Disk " + disk.Name + " is full"', "Disk {{ disk }} is full"), ('fmt.Sprintf("Usage %d%%free of %s", used, disk)', "Usage {{ count }}%free of {{ disk }}"),
                             ('fmt.Sprintf("%d%%")', "{{ count }}%"), ('fmt.Sprintf("v%s: %v", 2, err.Error())', "v{{ value }}: {{ err }}"), ('string(reason)', ""), ('fmt.Sprintf("%s took %v", name, x)', "{{ name }} took {{ duration }}")):
            self.assertEqual(go_text(code, {}), wanted, code)
        code = '''package x
import names "example.com/shop/names"
var all = []string{
	"example.com/shop/other",
}
func mount() {
	r.Event(pod, "Warning", other.Reason, "The disk is 80%full already")
	help := `r.Event(pod, "Warning", "Help", "Only an example of one")`
	text := "The first message here"
	text = describe(pod)
	r.Event(pod, "Warning", "Later", text)
	r.Event(pod, "Warning", names.Reason, "The disk is 100%done")
}
'''
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "a.go").write_text(code)
            for package in ("names", "other"):
                (Path(folder) / package).mkdir()
                (Path(folder) / package / "a.go").write_text(f'package {package}\nconst (\n\tReason = "From{package}"\n)\n')
            self.assertEqual(list(events(Path(folder))), [("The disk is 80%full already", ""), ("Fromnames", "The disk is 100%done")])

    def test_variables_of_go(self):
        code = """
	help := `r.Event(pod, "Warning", "Help", "Only an example of one")`
	one := "The first message here"
	one = describe(pod)
	two, err := "Nobody knows", check()
	three := "Rollout is not healthy"
	three += fmt.Sprintf(": %d of %d pods, %v%s",
		ready, wanted, cerr, detail)
	var four = "Waiting for " + time.Since(start).Round(time.Second)
	four += explain()
	if six := "It is down"; six != "" {
	if five := unknown + "certificate is not a CA"; five == "" {
	r.Event(pod, "Warning", "Rollout", three)
	r.Event(pod, "Warning", "Later", one)
"""
        names = assigned(code, {})
        self.assertEqual({name: names[name] for name in ("one", "two", "three", "four", "five", "six")},
                         {"one": "", "two": "", "three": "Rollout is not healthy: {{ lesser }} of {{ greater }} pods, {{ error }}", "four": "", "five": "", "six": "It is down"})
        self.assertEqual(len(list(calls(r"\.Event", code))), 2)
        code = """
func run() {
	message := "The disk is low"
	other := "Nothing to say"
	help := `An example:
	message = "The disk is fine"
	`
	if bad {
		message := "Only inside"
		other = "This one stays"
	} else if message := "Only in the else"; message != "" {
	}
"""
        names = assigned(code, {})
        self.assertEqual((names["message"], names["other"]), ("The disk is low", "This one stays"))
        for code, wanted in (('if bad { message = "Inner one" }', "Inner one"), ('if bad { message := "Inner one" }', "Outer one"), ('if bad { x := 1; message = "Inner one" }', "Inner one"), ("if sign == '}' {\n\tmessage := \"Inner one\"\n}", "Outer one"),
                             ('message = fmt.Sprintf("Failed on %s", host) + " after a timeout"', ""), ("message = fmt.Sprintf(\"Failed on %s, %c\", host, ')')", "Failed on {{ host }}, {{ value }}"), ('if bad { message = "Inner one"; stop() }', "Inner one"), ('message = join([]string{"a", "b"})', "")):
            self.assertEqual(assigned(f'message := "Outer one"\n{code}\n', {})["message"], wanted, code)
        for code, wanted in (('var message string = "Typed one"', "Typed one"), ('message := "first part " +\n\t"second part"', "first part second part"), ('message := "first part " +\n\tdisk.Name + " is full"\nother := 1', "first part {{ disk }} is full")):
            self.assertEqual(assigned(f"{code}\n", {})["message"], wanted, code)
        # The braces of a value are no block.
        for code, wanted in (('if bad{ message := "Inner one" }', "Outer one"), ('x := 1; if bad{ message := "Inner one" }', "Outer one"), ('if x := (T{}); bad{ message := "Inner one" }', "Outer one"), ('if x := []string{"a"}; bad{ message := "Inner one" }', "Outer one"), ('if bad{\n} else{ message := "Inner one" }', "Outer one"), ('for _, x := range []string{"a"} {\n\tmessage := "Inner one"\n}', "Outer one"), ('if same(T{A: 1}){ message := "Inner one" }', "Outer one"),
                             ('if message := fmt.Sprintf("Pod %s failed", Pod{}.Name); bad {', "Pod {{ Pod }} failed"), ('if message := "Inner one"; x == (T{a: U{}}) {', "Inner one"), ('if message := "Inner one"; same([]string{"a"}, struct{}{}) {', "Inner one"),
                             ('x := []T{\n\t{A: 1},\n\t{B: 2},\n}', "Outer one"), ('if bad {\n\tmessage := "Inner one"\n\tx := T{a: U{}}', "Inner one"), ('x := Funcs{Add: func(pod any) {\n\tmessage := "Inner one"', "Inner one"),
                             ('x := Funcs{Add: func(pod any) {\n\tmessage := "Inner one"\n}, Other: 1}', "Outer one"), ('message = "Second one"; if y == 2 {', "Second one")):
            self.assertEqual(assigned(f'message := "Outer one"\n{code}\n', {})["message"], wanted, code)
        # What an if declares before its condition is there in its else, too.
        for code, wanted in (('if message := "Inner one"; bad {\n} else {', "Inner one"), ('if message := "Inner one"; bad {\n} else if worse {\n} else {', "Inner one"), ('if bad {\n\tmessage := "Inner one"\n} else {', "Outer one"), ('if message := "Inner one"; bad {\n} else {\n}', "Outer one")):
            self.assertEqual(assigned(f'message := "Outer one"\n{code}\n', {})["message"], wanted, code)
        for given, wanted in ((["tries", "tries"], "{{ count }} and {{ count }}"), (["old", "new"], "{{ count }} and {{ count_again2 }}")):
            self.assertEqual(gather.written("%d and %d", given), wanted)
        self.assertEqual(gather.written("Mount %s%s failed: %v%s", ["pod.Name", "node.Name", "err", "detail"]), "Mount {{ pod }} {{ node }} failed: {{ err }}")

    def test_values_that_fit(self):
        for text, wanted in {"High CPU load: {{ $value }}%": {"96", "98"}, "Low disk space: {{ $value }} %": {"3", "4"}, "DiskSpaceLow {{ $value | humanizePercentage }}": {"3", "4"}, "Only {{ $value }}% free, more than usual": {"3", "4"}, "CPU over {$MAX.LIMIT}%": {"80", "75"}, "Usage {{ $value }}% Used": {"96", "98"}, "Only {{ $value }}% FREE, more than usual": {"3", "4"}}.items():
            for turn in range(9):
                self.assertIn(re.search(r"(\d+) ?%", fill(text, f"{turn}/{text}"))[1], wanted, text)
        # The key starts with the source, and the title comes after a "/".
        for text, wanted in {"Fewer than 3 nodes: {{ $value }} nodes": "2 nodes", "CPU above 99%: {{ $value | humanizePercentage }}": "99.5%", "Only {{ $value | humanizePercentage }} free, less than 1%": "0.8% free", "Only {{ $value | humanizePercentage }} free; CPU usage is above 90%.": "3% free"}.items():
            for key in (f"example/{text}/", f"example/Alert/{text}"):
                self.assertIn(f" {wanted}", fill(text, key), key)
        for turn in range(20):
            # A limit is about its own measurement, and a second value is another number.
            for text, low in {"Disk space low: {{ $value }}%; CPU usage is above 90%": True, "CPU usage is above 90%. Free disk space is low: {{ $value }}%": True,
                              "CPU usage is high: {{ $value }}%, memory is below 20%": False, "DiskFull: usage is {{ $value }}%, above 90%": False}.items():
                self.assertEqual(int(re.search(r": (?:usage is )?(\d+)%", fill(text, f"{turn}/{text}/"))[1]) < 50, low, text)
            for text in ("Scaled from {{ count }} nodes to {{ count_again2 }} nodes; both below 4 nodes", "Scaled from {{ count }} nodes to {{ count_again2 }} nodes; both above 100 nodes"):
                one, two = re.findall(r"(\d+) nodes", fill(text, f"{turn}/{text}/"))[:2]
                self.assertNotEqual(one, two)
            self.assertRegex(fill("{{ count }} to {{ count_again2 }}, so {{ count_again2 }}", str(turn)), r"^(\d+) to (?!\1,)(\d+), so \2$")
        text = "Fewer than 3 nodes: {{ count }}, {{ count_again2 }} and {{ count_again3 }} nodes"
        self.assertTrue(all(int(number) < 3 for number in re.findall(r"\d+", fill(text, f"src/{text}/"))[1:]))
        query = '{{ with printf "%s" .Labels.a | query }}{{ . | first | value }}{{ end }}'
        for turn in range(9):
            part, one, all_of = map(int, re.findall(r"\d+", fill("{{ $value | humanize }}% or " + query.replace("%s", "down") + " of " + query.replace("%s", "all") + " OSDs", str(turn))))
            self.assertEqual((part, one < all_of), (round(100 * one / all_of), True))
            self.assertRegex(fill(f"{query} and {query}", str(turn)), r"^(\d+) and \1$")
        ask = lambda name, how="": f'{{{{ with printf "{name}" .Labels.a | query }}}}{{{{ . | first | value{how} }}}}{{{{ end }}}}'
        for turn in range(9):
            # No division by zero, and a limit is about the part.
            self.assertRegex(fill(f"Fewer than 1 nodes: {{{{ $value }}}}% or {ask('a')} of {ask('b')} nodes", f"{turn}/Fewer than 1 nodes/"), r": 0% or 0 of (7|12) nodes$")
            self.assertRegex(fill(f"Fewer than 3 nodes: {ask('a')} of {ask('b')} nodes", f"{turn}/Fewer than 3 nodes/"), r": 2 of (7|12) nodes$")
            self.assertRegex(fill(f"{ask('a')} of {ask('b')} pods down; {ask('a')} failed, {ask('b')} in all", str(turn)), r"^(\d+) of (\d+) pods down; \1 failed, \2 in all$")
            # The value can be in the query itself, and what is used, free and all of it fits the percentage.
            some, limit = map(int, re.findall(r"\d+", fill(f"wants {{{{ $value }}}} shards, more than the max of {ask('a')}", str(turn))))
            self.assertLess(limit, some)
            some, limit = map(int, re.findall(r"\d+", fill(f"has {{{{ $value }}}} nodes, fewer than the minimum of {ask('a')}", str(turn))))
            self.assertGreater(limit, some)
            some, limit = map(int, re.findall(r"\d+", fill('It is {{ .Value }}c, above the threshold of {{ with printf "x" | query }}{{ . | first | value }}{{ else }}{{ "104" }}{{ end }}c', str(turn))))
            self.assertGreater(some, limit)
            whole = lambda name: f"{{{{ with printf `{name}\nor\n{name}_old` $labels.a | query | first | value | humanize }}}}{{{{ . }}}}{{{{ end }}}}"
            used, free, total = map(int, re.findall(r"\d+", fill(f"{{{{ $value }}}}% of total memory used. Memory free:\n  {whole('a')}. Total memory: {whole('b')}.", f"{turn}/High memory/")))
            self.assertEqual((free, total), (200 - 2 * used, 200))
            used, some, total = map(int, re.findall(r"\d+", fill(f"Using {ask('a / b')}% of available files. Open FDs: {ask('a')} Max FDs: {ask('b')}", f"{turn}/High files/")))
            self.assertEqual((some, total), (2 * used, 200))
        self.assertEqual(fill('{{ range query "x" }}{{ . | value | humanizeDuration }}{{ end }}', "k"), "12m 4s")
        self.assertEqual(fill('up for {{ with "x" | query }}{{ . | first | value | humanizeDuration }}{{ end }}', "k"), "up for 12m 4s")
        self.assertRegex(fill('{{ with printf "x" | query }}{{ . | first | value }}{{ else }}{{ $labels.limit }}{{ end }}%', "k"), r"^\d\d?%$")
        for turn in range(9):
            self.assertRegex(fill("Only {{ $value }}% free; CPU usage is above 90%.", str(turn) + "Only {{ $value }}% free; CPU usage is above 90%."), "^Only [34]% free")
            for text in ("Scaled from {{ count }} nodes to {{ count_again2 }} nodes; both above 100 nodes", "From {{ count }} nodes to {{ count_again2 }} nodes, fewer than 3 nodes", "From {{ value }}% to {{ value_again2 }}%, above 98%"):
                one, two = re.findall(r"([\d.]+)(?: nodes|%)", fill(text, f"{turn}{text}"))[:2]
                self.assertNotEqual(one, two, text)
        text = "CPU usage: {{ $value }}% used. Again: {{ $value }}%, or {{ $value }}"
        self.assertEqual(len(set(re.findall(r"\d+", fill(text, text)))), 1)
        text = "Disk usage at {{`{{ $value }}`}}%, above 85%"
        self.assertRegex(fill(text, text), "at 9[68]%")
        text = "used more than 75% for <%= p('time') %><% if_p('values') do | off | %> <% if !(off) %> <%= ': {{$value}}%' %> <% end %> <% end %>"
        self.assertRegex(fill(text, text), r"^used more than 75% for (12m|3h|2 days) : 9[68]%$")
        for text, wanted in {"Requests are {{ $value }}% of the prior 50 minute baseline which is above the threshold of 150%.": "180", "CPU {{ $value }}% is more than 98%": "99", "Only {{ $value }}% left, less than 1%": "0.8",
                             "Lag is above the defined threshold of 600secs. Current value is {{ $value }}secs": "720", "Fewer than 3 nodes: {{ $value }} nodes": "2", "Fewer than 1 nodes: {{ $value }} nodes": "0", "Fewer than 2 nodes: {{ count }} and {{ count_again2 }} nodes": "1 and 0", "Fewer than 1 secrets: {{ $value }} secrets": "0", "Free: {{ $value }} GB, less than 1 GB": "0.8", "Using {{ $value }} percent, above 90 percent": "95", "Using {{ $value }} Percent, above 96 Percent": "98"}.items():
            self.assertRegex(fill(text, text), rf"(?<![\d.]){re.escape(wanted)}(?=[% A-Za-z])", text)
        self.assertRegex(fill("{{ $value }} minutes late, seen over the last 500 minutes", "{{ $value }} minutes late, seen over the last 500 minutes"), r"^\d\d? minutes")
        self.assertEqual(len(set(re.findall(r"\d+", fill(gather.written("%s of %s", ["count(a)", "count(b)"]), "x")))), 2)
        text = "Usage is above {{ $threshold }}%: {{ $value }}%"
        limit, now = re.findall(r"\d+", fill(text, text))
        self.assertLess(int(limit), int(now))
        self.assertRegex(fill("Thanos Query {{$labels.job}}%s is failing", "x"), "Query [a-z]+ is failing")
        for turn in range(9):
            server, labels = re.findall("(?:instance |instance=)([\\w-]+)", fill("Slow (instance {{ $labels.instance }}) LABELS: {{ $labels }}", str(turn)))
            self.assertEqual(server, labels)
            self.assertNotRegex(fill("Scaled from {{ count }} to {{ count_again2 }}", str(turn)), r"from (\d+) to \1$")
        self.assertEqual(clean("Check your <a href='x'>settings</a>. It <b>fails</b> now", None), "Check your settings. It fails now")

    def test_states(self):
        self.assertRegex(fill("Pool is in {{ $labels.pool_state }} state"), "in (failed|degraded|unknown) state")
        self.assertRegex(fill("Node has {{ $labels.condition }}"), "has (Disk|Memory)Pressure")
        self.assertRegex(fill("Many HTTP {{ $labels.status }} errors"), "HTTP 50[03] errors")
        self.assertRegex(fill("HTTP probe failed: the pod is in {{ $labels.phase }}"), "in (failed|degraded|unknown)$")
        self.assertRegex(fill("HTTP probe failed because the backend is in {{ $labels.status }} state"), "in (failed|degraded|unknown) state$")
        self.assertRegex(fill("HTTP {{ $labels.status }} errors, below 500 errors", "HTTP {{ $labels.status }} errors, below 500 errors"), "^HTTP 50[03] errors")
        text = "HTTP {{ $labels.status }} errors, again {{ $labels.status }} state"
        self.assertRegex(fill(text, text), r"^HTTP (\w+) errors, again \1 state$")
        self.assertRegex(fill("Errors {{ $labels.status }}", "x/HTTP errors/Errors {{ $labels.status }}"), "^Errors 50[03]$")
        self.assertRegex(fill("HTTP check of a node with {{ $labels.condition }}"), "with (Disk|Memory)Pressure$")
        self.assertRegex(fill("It answers {{ $labels.status_code }}"), r"\d+$")

    def test_numbers_in_python(self):
        self.assertEqual(message(ast.parse("10 % 3", mode="eval").body), "{{ value }}")
        many = gather.written(" ".join(["%d"] * 11), [f"some{number}" for number in range(11)])
        self.assertIn("{{ count_again11 }}", many)
        self.assertEqual(fill("{{ count_again13 }}", "x"), fill("{{ count }}", "x"))

    def test_values_in_order(self):
        for text, first in {"Engine successfully expanded size from %d to %d": "<", "Scaled down replica set %s from %d to %d": ">", "Deactivated %s %s/%s from %d to %d": ">", "Step %d/%d completed": "<", "quorum lowered %d -> %d for %s": ">",
                            "All online for '%s > %s': expected %d but only have %d": ">", "sequence %d past last stream sequence of %d": ">", "slot index %d is less than cache buffer len %d": "<", "Scaled up %s from %d to %d": "<", "upgrade from %d to %d finished": "<", "downgrade from %d to %d finished": ">"}.items():
            template = gather.written(text, [f"some{letter}" for letter in "abcdefghi"])
            for turn in range(9):
                one, two = (int(number) for number in re.findall(r"\b\d+\b", fill(template, str(turn))))
                self.assertTrue(one < two if first == "<" else one > two, fill(template, str(turn)))
        for text, given, order in (("Expanded from %d to %d; %d is greater than %d", "abcb", lambda a, b, c, d: a < b == d < c), ("%d is greater than %d; %d is greater than %d", "abcd", lambda a, b, c, d: a > b != d < c)):
            for turn in range(9):
                filled = fill(gather.written(text, [f"some{letter}" for letter in given]), str(turn))
                self.assertTrue(order(*map(int, re.findall(r"\d+", filled))), filled)
        contradiction = "{{ a_count }} is greater than {{ b_count }}, {{ b_count }} is greater than {{ a_count }}"
        self.assertEqual(gather.in_order(contradiction), contradiction)
        self.assertEqual(fill(gather.written("Wanted version (%s) is newer than the used version (%s). It stays at (%s)", ["wantedVersion", "version", "currentVersion"]), "x"), "Wanted version (13.4.1) is newer than the used version (2.8.0). It stays at (2.8.0)")
        self.assertEqual(fill(gather.written("Wanted version (%s) is newer than the used version (%s); pinned (%s) is newer than the old one (%s)", ["aVersion", "bVersion", "cVersion", "dVersion"]), "x"),
                         "Wanted version (13.4.1) is newer than the used version (2.8.0); pinned (13.4.1) is newer than the old one (2.8.0)")
        for text, wanted in {"Copy took %s and failed on %s": "Copy took {{ duration }} and failed on {{ duration }}", "Failed on %s, copy took %s": "Failed on {{ duration }}, copy took {{ duration }}", "Try %s of %d": "Try {{ count }} of {{ count }}"}.items():
            self.assertEqual(gather.written(text, ["elapsed", "elapsed"]), wanted)
        self.assertEqual(gather.written("Copy took %s and %d bytes", ["x", "x"]), "Copy took {{ count }} and {{ count }} bytes")
        self.assertEqual(fill(gather.written("Wanted (%s) is newer than (%s); (%s) is newer than (%s)", ["aVersion", "bVersion", "bVersion", "cVersion"]), "x"), "Wanted (13.4.1) is newer than (2.8.0); (2.8.0) is newer than (1.9.3)")
        self.assertRegex(fill(gather.written("Scaled %s ReplicaSet %s (revision %d) from %d to %d", ["scalingOperation", "rs.Name", "rev", "old", "new"]), "x"), r"^Scaled up ReplicaSet \w+ \(revision \d+\) from [34] to (7|12)$")
        for text, wanted in {"80%%s, done": "80%s, done", "%%d": "%d", "50%% of %%v": "50% of %v"}.items():
            self.assertEqual(fill(gather.written(text, []), "x"), wanted)
        self.assertEqual(gather.written("%s Pod %s in StatefulSet %s successful", ["cases.Title(language.English).String(verb)", "pod.Name", "set.Name"]), "Create Pod {{ pod }} in StatefulSet {{ set }} successful")
        self.assertEqual(gather.named("Port 1 is closed in IPv{failed}, not in IPv{passed}"), "Port 1 is closed in IPv6, not in IPv4")
        self.assertEqual(gather.written("Copy took %s and then %s", ["elapsed", "other"]), "Copy took {{ duration }} and then {{ other }}")
        self.assertRegex(fill(gather.written("resize of pod %s from %d to %s", ["pod", "old", "cpu"]), "x"), r"from \d+ to \d+$")
        self.assertRegex(fill(gather.written("scaled from %s to %d after %d attempts", ["pod", "new", "new"]), "x"), r"after \d+ attempts$")
        self.assertEqual(gather.written("offset %d is less zero", ["slot"]), "offset -1 is less zero")
        self.assertRegex(fill(gather.written("failing over from %s to %s", ["size", "pod"]), "x"), r"from (shop|billing)-\S+ to (shop|billing)-\S+$")
        self.assertRegex(fill(gather.written("moved from %s to %s", ["old", "new"]), "x"), "from [a-z]+ to [a-z]+$")

    def test_positional_values(self):
        for text, wanted in {"is above the threshold of %s%%.": "is above the threshold of 80%.", "is more than %ss behind%s.": "is more than 10s behind.", "expires in less than %s%s.": "expires in less than 15m.",
                             "above the threshold of %(limit)s%%s.": "above the threshold of 7.", "Cluster%s has failed": "Cluster has failed", "in the last %d minutes": "in the last 10 minutes"}.items():
            self.assertEqual(fill(text), wanted)

    def test_links(self):
        for text, wanted in {"Scrapes fail. Check <https://example.com/a?b=1>.": "Scrapes fail.", "Scrapes fail. Messages are found in https://example.com/a. Restart it.": "Scrapes fail. Restart it.",
                             "Look at https://example.com/mount for more": "Look at for more", "It failed for app-1 .": "It failed for app-1.", "It is slow. See https://example.com/a, https://example.com/b.": "It is slow.", "dashboard - https://example.com/a, mail is slow": "dashboard - mail is slow", "Scrapes fail. See https://example.com/a for more information.": "Scrapes fail.", "Scrapes fail. More info: https://example.com/a.": "Scrapes fail.", "Check https://example.com/a. Scrapes fail.": "Scrapes fail.", "Disk full. See (https://example.com/a).": "Disk full.", "Failed. Check https://example.com/a, then retry.": "Failed. Check, then retry.", "Apply a quota. https://example.com/a, the owner": "Apply a quota. the owner", "Scrapes fail. The API is down at https://example.com.": "Scrapes fail. The API is down at.", "It failed (see https://example.com/a). Restart it.": "It failed. Restart it.", "Rules (https://example.com/a, https://example.com/b) apply": "Rules apply", "'As part of content migration, this file is moved": ""}.items():
            self.assertEqual(clean(text, None), wanted)

    def test_numbered_fields(self):
        for code, wanted in (("'{1} of {0}'.format(host, disk)", "{{ disk }} of {{ host }}"), ("'{} of {}'.format(disk, host)", "{{ disk }} of {{ host }}"), ("'{disk:>4}'.format(disk=x)", "{{ disk }}"), ("'{{a}} {0} times'.format(3)", "{a} {{ value }} times")):
            self.assertEqual(message(ast.parse(code, mode="eval").body), wanted)

    def test_words_that_look_like_a_success(self):
        for title, wanted in {"The certificate installed on the gateway expires in 21 days": "deadline", "Packets dropped. Verify network policies are correct.": "errors",
                              "VeleroRepositoryMaintenanceFailed": "errors", "Scheduled maintenance failed": "errors", "Service has not been started": "?", "Garden irrigation never started": "?", "Service errors resolved": "errors", "It has recovered": "success", "Failed to check if the database is up to date": "errors", "The database is up to date": "success", "Failed to renew certificate installed on gateway": "errors", "Certificate issued": "success", "No failures, completed successfully": "success", "0 failed, 3 updated": "installed", "3 updated, 0 failed": "installed", "0 updated, 0 failed": "?", "3 updated, 2 failed": "deploy-failed", "Batch 'import-orders' completed (0 failed)": "success", "Node edge-1 v2.8.0 failed": "errors", "VaultNoFailureTolerance": "errors", "Build completed without any failure": "success", "Service started without errors": "success", "Certificate renewed, not expired": "success", "Completed successfully without any failures": "success", "3 failures, others completed successfully": "errors", "Failed to load auto-renewed certificate": "errors", "Auto-renewed certificate expired": "deadline", "DNS is correctly set, but server is down": "unreachable", "Failed: database already created": "errors", "Unable to verify pod created": "errors", "Service hasn't started": "?", "Maintenance of the database cluster in rack 12 has failed": "errors", "Maintenance of the database cluster": "other", "db-1 is in maintenance while configured as failover": "other", "Scheduled maintenance of app-1": "other", "Kafka errors in events.order.created": "errors", "Certificate installed": "success"}.items():
            self.assertEqual(kind({"source": "x", "title": title, "summary": ""})[0], wanted, title)

    def test_values_that_belong_together(self):
        for now, wanted in (("ip", "PUBLIC_IP"), ("ip", "correct_ip"), ("value", "expected"), ("mx", "recommended_mx"), ("existing_ns", "correct_ns"), ("tlsa25", "tlsa25_expected"),
                            ("existing_rdns_v4", "domain"), ("existing_rdns_v4", "existing_rdns_v6"), ("SOARecord", "SOASecondary")):
            self.assertNotEqual(MAIL[now], MAIL[wanted], now)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "locales").mkdir()
            (Path(folder) / "locales/en.json").write_text(json.dumps({"diagnosis_ram_low": "The system has {available} ({available_percent}%) RAM available (out of {total}).",
                                                                      "diagnosis_diskusage_low": "Storage {mountpoint} has only {free} ({free_percent}%) space remaining (out of {total})."}))
            for text, _ in yunohost(Path(folder)):
                part, percent, total = (float(number) for number in re.findall(r"\d+(?:\.\d+)?", text))
                self.assertAlmostEqual(100 * part / total, percent, delta=0.6, msg=text)

    def test_what_ended_has_a_date_before_today(self):
        found = [(date[1], texts) for *_, format in tools() for texts in variations(format)
                 if (date := re.search(r"(?:\bexpired|was valid until|was due).{0,40}?(\d{4}-\d\d-\d\d)", " ".join(texts)))]
        self.assertGreater(len(found), 50)
        self.assertFalse([texts for date, texts in found if date >= TODAY.isoformat()])

    def test_each_format_has_its_own_number(self):
        numbers = [(name, index) for name, _, index, _ in tools()]
        self.assertEqual(len(numbers), len(set(numbers)))

    def test_nothing_that_we_fill_is_in_the_test(self):
        held = [json.loads(line) for line in (ROOT / "data/heldout.jsonl").read_text().splitlines()]
        check = gather.tested(held)
        self.assertTrue(all(check(row["title"], row["summary"]) for row in held))
        self.assertFalse([texts for *_, format in tools() for texts in variations(format) if check(*texts)])
        self.assertFalse([row["title"] for row in gather.our_own() if check(row["title"], row["summary"])])

    def test_a_format_is_one_kind(self):
        # rough.py counts all the variations of a format as the kind of the first.
        for name, file, index, format in tools():
            if name == "nats-io/jsm.go":
                self.assertEqual(len({kind({"source": name, "title": title, "summary": summary}) for title, summary in variations(format)}), 1, format)

    def test_words_of_nats(self):
        for title in ("5 offline hosts in production", "Docker image is unpinned"):
            self.assertNotIn(kind({"source": "x", "title": title, "summary": ""})[0], ("redundancy", "other"), title)
        for title, wanted in {"CRITICAL ORDERS Crit:1 replicas offline": "redundancy", "CRITICAL JetStream Crit:94% storage": "capacity", "CRITICAL mailer Crit:Ack Pending: 1000": "slow",
                              "[RAFT] Stream ORDERS lost quorum of 3 peers": "down", "[RAFT] Stream ORDERS elected nats-1 of 3 peers": "other", "[Restore Complete] ORDERS restored 812 MiB bytes": "success"}.items():
            self.assertEqual(kind({"source": "x", "title": title, "summary": ""})[0], wanted, title)
        for name in ("$g.brokerDownFor", '$g.brokerDownFor | printf "%s"'):
            self.assertIn(fill(f"silent for {{{{ {name} }}}}", ""), [f"silent for {time}" for time in values("duration")])

    def test_words_of_a_name(self):
        for title, wanted in {"SparesMissing event on /dev/md0:backup-1": "redundancy", "FailSpare event on /dev/md0:backup-1": "redundancy", "Backup of backup-1 failed": "job-failed",
                              "Fedora Linux 40 has stopped receiving critical software updates": "end-of-support"}.items():
            self.assertEqual(kind({"source": "x", "title": title, "summary": ""})[0], wanted, title)

    def test_quotes_at_the_end(self):
        for text, wanted in (("Unable to stop the service 'wiki'", "Unable to stop the service 'wiki'"), ("'apt-get' missing", "'apt-get' missing"),
                             ("'All of it'", "All of it"), ("'", ""), ("'Identifies when 'x' reads the disk.'", "'x' reads the disk."), ("desired weight 12'", "desired weight 12"), ("Don't use the users' folder", "Don't use the users' folder")):
            self.assertEqual(clean(text, None), wanted)

    def test_failures_in_nested_blocks(self):
        for code, wanted in (
            ("r.status_extended = 'Before'\nif bad:\n    r.status = 'FAIL'", ["Before"]),
            ("if bad:\n    r.status = 'FAIL'\nr.status_extended = 'After'", ["After"]),
            ("for p in ports:\n    if p.open:\n        r.status = 'FAIL'\n        break\nr.status_extended = 'After the loop'", ["After the loop"]),
            # What it says about a PASS isn't about the FAIL that comes later.
            ("r.status = 'PASS'\nr.status_extended = 'Fine'\nif bad:\n    r.status = 'FAIL'\nif bad:\n    r.status_extended = 'Bad'", ["Bad"]),
            ("r.status = 'PASS'\nif bad:\n    r.status = 'FAIL'\nif names:\n    r.status_extended = 'Bad'\nelse:\n    r.status_extended = 'Fine'", ["Bad"]),
            ("r.status = 'FAIL'\nif virtual:\n    r.status_extended = 'Virtual'\nelse:\n    r.status_extended = 'None'", ["Virtual", "None"]),
            ("r.status = 'PASS'\nr.status_extended = 'Fine'\nif bad:\n    r.status_extended = 'Bad'\n    r.status = 'FAIL'", ["Bad"]),
            ("r.status = 'PASS'\nif bad:\n    r.status = 'FAIL'\nif r.status == 'FAIL':\n    r.status_extended = 'Bad'\nelse:\n    r.status_extended = 'Fine'", ["Bad"]),
            # Nobody gets a message that another one replaces.
            ("r.status = 'FAIL'\nr.status_extended = 'Old'\nif few:\n    r.status_extended = 'Few'\nelse:\n    r.status_extended = 'Many'", ["Few", "Many"]),
        ):
            self.assertEqual(failures(ast.parse(code).body), wanted, code)

    def test_titles_of_wanted_settings(self):
        for title in ("Enable at-rest encryption for EMR clusters.", "Disable serial port connectivity", "Send notification emails", "Ensure that logs are kept", "Buckets should be private"):
            self.assertTrue(WANTED.search(title), title)
        for title in ("Legacy metadata endpoints enabled.", "Email Alerts Disabled", "No HEALTHCHECK defined", "Unencrypted S3 bucket."):
            self.assertFalse(WANTED.search(title), title)

    def test_old_expressions_of_zabbix(self):
        self.assertTrue(unfilled('Disk {7:"7"} full'))
        for text in ("Retry {1..5} times", "Queue {0,3} items"):
            self.assertFalse(unfilled(text), text)

    def test_a_message_needs_words(self):
        for text in ("{{ value }}", "{{ value }}.", "{{ user.name }}: {{ value }}"):
            self.assertFalse(says(text), text)
        self.assertTrue(says("Bucket {{ bucket.name }} is public."))

    def test_the_wording_of_the_end_of_support(self):
        self.assertEqual(kind({"title": "Unsupported version of Yarn on backup-1", "summary": "", "source": "endoflife-date/endoflife.date"})[0], "end-of-support")

    def test_every_failure_of_prowler(self):
        code = """
for host in hosts:
    report = Report()
    report.status = "FAIL"
    report.status_extended = "First"
    findings.append(report)
    report = Report()
    report.status_extended = "Second"
    report.status = "FAIL"
    report = Report()
    report.status = "FAIL"
    if host.old:
        report.status_extended = "Third"
    elif host.new:
        report.status = "PASS"
        report.status_extended = "Not one"
    else:
        report.status_extended = "Fourth"
    report = Report()
    report.status_extended = "Not one"
"""
        self.assertEqual(failures(ast.parse(code).body), ["First", "Second", "Third", "Fourth"])


    def test_each_source_is_there_once(self):
        names = [source["name"] for source in SOURCES["repository"] + SOURCES["dataset"]]
        self.assertEqual([name for name in names if names.count(name) > 1], [])

    def test_text_that_helm_writes(self):
        self.assertEqual(fill('{{ "{{ $value }} partitions of {{ $labels.topic }}" }}', None), fill("{{ $value }} partitions of {{ $labels.topic }}", None))
        two = '{{ "first" }} and {{ "second" }}'
        self.assertNotIn('first" }}', fill(two, None))
        self.assertIn("x", fill('{{ with "a" | query }}x{{ end }} and {{ with "b" | query }}y{{ end }}', None))
        usual = """above {{ with printf "limit{name='%s'}" .Labels.name | query }}{{ . | first | value }}{{ else }}{{ "80" }}{{ end }}% now"""
        self.assertEqual(fill(usual, "x"), "above 80% now")
        self.assertEqual(fill(usual.replace('{{ "80" }}', "80"), "x"), "above 80% now")
        self.assertEqual(fill(usual.replace('{{ "80" }}', ' {{- "80" -}} '), "x"), "above 80% now")
        self.assertEqual(fill(r'{{ "say \"hi\" to {{ $labels.pod }}" }}', None), f'say "hi" to {values("pod")[0]}')
        asks = """running for {{ with printf "query{hostname='%s'}" .Labels.hostname | query }}{{ . | first | value | printf "%.2f" }} seconds{{ end }}"""
        self.assertFalse(unfilled(fill(asks, None)), fill(asks, None))
        self.assertTrue(fill(asks, None).endswith(" seconds"))

    def test_fields_of_falco(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "rules.yaml").write_text("- a text\n- list: some\n- rule: Namespace\n  output: Namespace change (setns) by a program (user=%user.name)\n- rule: Backdoor\n  output: SSHD loaded %fd.name with parent %proc.pname below %proc.aname[2] of %user.name | file=%fd.name\n")
            self.assertEqual(list(falco(Path(folder))), [("Namespace", "Namespace change (setns) by a program"), ("Backdoor", "SSHD loaded {{ file }} with parent {{ process }} below {{ process }} of {{ value }}")])
        for text in ("more than [[ .threshold ]]%", "loaded %fd.name", "%sIsDown"):
            self.assertTrue(unfilled(text), text)

    def test_one_branch(self):
        channel = "Channel: {{ with $labels.channel }}{{ . }}{{ else }}{{ with $labels.job }}{{ . }}{{ else }}(default){{ end }}{{ end }}"
        for text, wanted in {channel: "Channel: {{ $labels.channel }}", "{{ if a }}x{{ else if b }}y{{ else }}z{{ end }} now": "x now", "{{- if a -}}{{- else -}}y{{- end }}": "y", "{{ if a }}{{ else if b }}y{{ else }}z{{ end }}": "y", "{{ if a }}{{ else if b }} {{ else }}z{{ end }}": "z", "{{ if a }}x{{ end }}": "{{ if a }}x{{ end }}"}.items():
            self.assertEqual(one_branch(text), wanted)
        for text, wanted in {"{{ if a }}failed {{ if b }}again{{ end }}{{ else }} succeeded{{ end }}": "failed again", "{{ if a }}{{ if b }}{{ if c }}x{{ end }}{{ end }}{{ else }}y{{ end }}": "x", "{{ if a }}x{{ else }}y{{ if b }}z{{ end }}{{ end }}": "x",
                             '{{ if a }}at {{ with "q" | query }}{{ . | first | value }}{{ end }}{{ else }}unknown{{ end }}': "at 12"}.items():
            self.assertRegex(fill(text, "x"), "^at \\d+$" if wanted == "at 12" else f"^{wanted}$", text)
        self.assertEqual(fill('{{ with "a" | query }}{{ if . }}OK{{ else }}{{ "fallback" }}{{ end }}{{ end }}', "x"), "OK")
        self.assertRegex(fill("parent {{ process }} running {{ cmdline }}", "x"), "^parent (nginx|postgres|bash|python3) running (curl|cat|ls) ")

    def test_checks_of_nextcloud_and_wordpress(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "apps/settings/lib/SetupChecks").mkdir(parents=True)
            (folder / "wp-admin/includes").mkdir(parents=True)
            (folder / "apps/settings/lib/SetupChecks/Mail.php").write_text("""
                public function getName(): string { return $this->l10n->t('Email test'); }
                public function run(): SetupResult {
                    return SetupResult::warning($this->l10n->t('You haven\\'t set your email server yet.'));
                    return SetupResult::error($this->l10n->t('PHP %1$s is deprecated since long ago', [1]));
                }""")
            (folder / "wp-admin/includes/class-wp-site-health.php").write_text("""
                'label' => __( 'Your plugins are all up to date' ),
                'status' => 'good',
                $result['label'] = __( 'You should remove inactive plugins' );
                'label' => __( 'Plugin Versions' ),
                'test' => 'plugin_version',""")
            self.assertEqual(list(gather.nextcloud(folder)), [("Email test", "You haven't set your email server yet.")])
            self.assertEqual([title for title, _ in gather.wordpress(folder)], ["Your plugins are all up to date", "You should remove inactive plugins"])

    def test_what_is_in_the_test(self):
        check = gather.tested([{"title": "Lock Deleted", "summary": ""}, {"title": "Google BigQuery", "summary": "Some queries fail with errors"}])
        self.assertTrue(check("Lock Deleted", ""))
        self.assertTrue(check("Google BigQuery", "Google"))
        self.assertTrue(check("Some queries fail with errors", ""))
        self.assertFalse(check("Disk is full", ""))
        self.assertFalse(check("Google BigQuery", "All the tables were lost yesterday"))
        # The name of an app can be the summary of any alert.
        check = gather.tested([{"title": "Could not update container", "summary": "billing"}, {"title": "Ticket reminder", "summary": "Ticket 4187"}])
        self.assertFalse(check("Too many restarts", "billing"))
        self.assertFalse(check("Not solved", "Ticket 12"))
        self.assertTrue(check("Could not update container", "billing"))
        # A long one is cut in the training texts, and has no links.
        long = "The [server](https://example.com/a) reads files that it should not. " + "Somebody can send a request without any password. " * 9
        self.assertTrue(gather.tested([{"title": "A flaw", "summary": long}])(gather.clean("A flaw", None, False), gather.clean(long, None, False)))

    def test_words_of_a_value(self):
        self.assertEqual(gather.fitting("Failed to read the file at {{ path }}, state {{ state }} on {{ database }}"), "Failed to read the file at {{ path }}, state {{ state }} on {{ database }}")
        self.assertEqual(gather.fitting("Expired at {{ expiresAt }}, seen at {{ last_seen_time }}"), "Expired at {{ timestamp }}, seen at {{ timestamp_again2 }}")
        self.assertEqual(gather.fitting("Failed in {{ storage }}, finished in {{ elapsedTime }}"), "Failed in {{ storage }}, finished in {{ duration }}")
        self.assertEqual(gather.fitting("{{ account }} has {{ podCount }} pods, {{ hcount }} hosts and {{ report }}"), "{{ account }} has {{ count }} pods, {{ count_again2 }} hosts and {{ report }}")

        self.assertEqual(gather.fitting("Replicas {{ replicaCount }} of {{ replicaCount_again2 }} ready"), "Replicas {{ count }} of {{ count_again2 }} ready")

        self.assertEqual(gather.fitting("Pods {{ podCount }}, nodes {{ nodeCount }}, pods {{ podCount }}"), "Pods {{ count }}, nodes {{ count_again2 }}, pods {{ count }}")
        self.assertEqual(gather.in_order("Copied from {{ local_path }} to {{ remote_path }}"), "Copied from {{ local_path }} to {{ local_path_again2 }}")
        self.assertEqual(gather.in_order("State change from {{ state }} to {{ state }}"), "State change from {{ state }} to {{ state_again2 }}")
        self.assertEqual(gather.fitting("Took {{ elapsed }}ms for {{ count }} of {{ count_again2 }}"), "Took {{ count_again3 }}ms for {{ count }} of {{ count_again2 }}")
        # With a unit it is a number.
        self.assertEqual(gather.fitting("Not reachable for {{ elapsed }}ms, sleeping {{ interval }} seconds, {{ age }}s old"), "Not reachable for {{ count }}ms, sleeping {{ count_again2 }} seconds, {{ count_again3 }}s old")
        self.assertEqual(gather.fitting("Failed to restore {{ resource }}s"), "Failed to restore {{ resource }}s")
        self.assertEqual(gather.fitting("Backup completed (start time: {{ start_time }})"), "Backup completed (start time: {{ timestamp }})")

    def test_formats_of_python_and_c(self):
        def of(code):
            return gather.python_text(ast.parse(code, mode="eval").body, [])

        self.assertEqual(of('"Backup {} at 90% of %s failed".format(name)'), "Backup {{ name }} at 90% of %s failed")
        self.assertEqual(of('_("Copy {0} to {1}, and {0} is {{old}}").format(first, second)'), "Copy {{ first }} to {{ second }}, and {{ first }} is {old}")
        self.assertEqual(of('f"Moved from {src.name} to {dst.name}, {src.name} is free"'), "Moved from {{ name }} to {{ name_again2 }}, {{ name }} is free")
        self.assertEqual(gather.of_c("Node %.*s left at %d%% of %s", ["len", "name", "load", "host"]), ("Node %v left at %d%% of %v", ["name", "load", "host"]))

    def test_values_of_a_server(self):
        entry = 'MessageEntry{ "%s", { "About it", "%s", "Critical", 1, { %s }, "None.", }},'
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "redfish-core/include/registries/openbmc_message_registry.hpp"
            file.parent.mkdir(parents=True)
            file.write_text("\n".join((
                entry % ("Low", "%1 sensor crossed a critical low threshold going low. Reading=%2 Threshold=%3.", '"string", "number", "number",'),
                entry % ("Added", "%1 %2 with serial number %3 was installed.", '"string", "string", "string"'),
                entry % ("Events", "%1 events were lost.", '"number"'))))
            self.assertEqual([text for _, text in gather.openbmc(Path(name))], [
                "CPU1 Temp sensor crossed a critical low threshold going low. Reading=4 Threshold=5.", "Power supply PSU1 with serial number ACME0142 was installed.", "{{ count }} events were lost."])

    def test_notes_of_the_ports(self):
        with tempfile.TemporaryDirectory() as name:
            (Path(name) / "UPDATING").write_text("Read this.\n\n20261224:\n  AFFECTS: users of security/openbao\n  AUTHOR: ana@example.com\n\n  Migrate the storage\n  first.\n\n    # bao migrate\n")
            (Path(name) / "MOVED").write_text("# comment\nwww/old|www/new|2026-01-02|Has expired: Unmaintained upstream, use www/new\nwww/a|www/b|2026-01-02|Moved to a new category\n")
            self.assertEqual(list(gather.ports(Path(name))), [("users of security/openbao", "Migrate the storage first."), ("www/old", "Has expired: Unmaintained upstream, use www/new")])
        self.assertEqual(kind({"source": "freebsd/freebsd-ports", "title": "www/old", "summary": "Has expired: Upstream abandoned"})[0], "end-of-support")

    def test_a_name_of_the_test_is_not_an_alert(self):
        check = gather.tested([{"title": "k9s v0.51.0", "summary": "A new version of the tool is here"}, {"title": "Backup of the server failed", "summary": "Disk full on it"}])
        self.assertFalse(check("db-1", "is offline"))
        self.assertTrue(check("k9s v0.52.0", "A new version of the tool is here"))
        self.assertTrue(check("Backup of the server failed", ""))

    def test_a_unit_needs_a_number(self):
        self.assertRegex(gather.clean("Only {{ free_space }}GB left", "a"), r"^Only \d+GB left$")
        self.assertRegex(gather.clean("Expires in {{ token_lifetime }} days", "a"), r"^Expires in \d+ days$")
        self.assertEqual(gather.clean("Not vacuumed in over %g days.", "a"), "Not vacuumed in over 10 days.")

    def test_notes_have_no_placeholders(self):
        text = gather.plain("The output path changed from `$out` to `$out/share`, see `services.web.sites.<name>.port` and users.&lt;name&gt;.group")
        self.assertIsInstance(text, gather.Prose)
        self.assertEqual(gather.plain(r"See [\#108938](https://example.com/108938) for details"), "See #108938 for details")
        self.assertEqual(gather.plain("[](#opt-services.cgit) always had the backend of snapshot-<id>"), "services.cgit always had the backend of snapshot-id")
        self.assertEqual(gather.plain("Set {option}`a.b` to `${pkgs.zsh}` or `${shell}`"), "Set a.b to ${pkgs.zsh} or ${shell}")
        self.assertEqual(gather.clean(text, "a", False), "The output path changed from $out to $out/share, see services.web.sites.name.port and users.name.group")

    def test_notes_for_who_upgrades(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name) / "releasenotes/notes"
            folder.mkdir(parents=True)
            (folder / "a.yaml").write_text("upgrade:\n  - |\n    Operators must set ``[api] key`` before\n    upgrading.\n\n    More details.\nfixes:\n  - Must not be here at all, never\n")
            self.assertEqual(list(gather.openstack(Path(name))), [("Operators must set [api] key before upgrading.", "")])

    def test_attacks_of_the_network(self):
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "scripts/locales/en.lua"
            file.parent.mkdir(parents=True)
            file.write_text("""lang = {
  ["alert_messages"] = {
    ["icmp"] = "%{entity} is an ICMP flooder [%{value} &gt; %{threshold} flows/sec]",
    ["icmp_descr"] = "Trigger an alert when there is a flood",
    ["other"] = "Nobody knows the value %{strange} here",
  },
  ["alerts_dashboard"] = {
    ["syn"] = "SYN Scan Attacker",
  },
  ["flow_risk"] = {
  },
}
""")
            self.assertEqual([title for title, _ in gather.ntopng(Path(name))], ["app-2 is an ICMP flooder [214 > 100 flows/sec]", "SYN Scan Attacker"])

    def test_line_of_a_device(self):
        with tempfile.TemporaryDirectory() as name:
            (Path(name) / "a.xml").write_text("""<events><event><descr>Long redundancy text of its maker</descr>
<logmsg dest="logndisplay">&lt;p>Cisco Event: redundancySwitchover trap received peer=%parm[#1]%.&lt;/p></logmsg></event>
<event><logmsg dest="logndisplay">Link up on %parm[#1]%</logmsg></event></events>""")
            self.assertEqual(list(gather.opennms(Path(name))), [("Cisco Event: redundancySwitchover trap received", "")])
        self.assertEqual(gather.without_name("Standby node "), "Standby node")
        self.assertEqual(gather.without_name("Standby lost peer = "), "Standby lost ")
        self.assertEqual(gather.without_name("Redundant Power Supply failure: "), "Redundant Power Supply failure")

    def test_log_of_a_cluster(self):
        with tempfile.TemporaryDirectory() as name:
            (Path(name) / "A.java").write_text("""
LOG.warn("Broker {} is dead, last seen {}",
    brokerId, seen);
LOG.info("Node " + id + " is dead");
LOG.error("Failed to parse the quorum option, no quorum");
// LOG.warn("This node lost the quorum");
LOG.warn("Replica is lagging {}% behind the leader", lag);
""")
            (Path(name) / "a.c").write_text("""serverLog(LL_NOTICE, "Failover election won: "
    "I'm the new primary after %lld ms.", (long long) elapsed);
serverLog(LL_WARNING, "Replica %s is lagging %d%% of the limit", replica, lag);""")
            self.assertEqual(sorted(title for title, _ in gather.cluster(Path(name))), ["Broker {{ brokerId }} is dead, last seen {{ seen }}", "Failover election won: I'm the new primary after {{ count }} ms.",
                "Replica is lagging {{ lag }}% behind the leader", "Replica {{ replica }} is lagging {{ count }}% of the limit"])

    def test_changes_of_the_images(self):
        with tempfile.TemporaryDirectory() as name:
            (Path(name) / "docker-wiki.md").write_text("* **10.07.25:** - Rebase to Alpine 3.22. Existing users should update their [nginx](https://a.b) confs. More.\n* **01.01.20:** - Initial Release.\n")
            self.assertEqual(list(gather.linuxserver(Path(name))), [("wiki updated", "Rebase to Alpine 3.22. Existing users should update their nginx confs.")])

    def test_log_of_python(self):
        with tempfile.TemporaryDirectory() as name:
            (Path(name) / "a.py").write_text("""
LOG.info("Backup %(name)s finished in %(elapsed)s", {"name": n, "elapsed": t})
LOG.info("Starting the backup now")
logger.error(f"Failed to restore {backup.name}: {e}")
logger.error("Bad value of the option")
logger.info("Pruned %d old backups", n)
logger.info(f"Restored {len(files)} files")
print("Backup finished well")
""")
            self.assertEqual([title for title, _ in gather.python(Path(name))], ["Backup {{ name }} finished in {{ duration }}", "Failed to restore {{ name }}: {{ error }}", "Pruned {{ count }} old backups", "Restored {{ count }} files"])

    def test_first_words_of_a_release(self):
        self.assertEqual(first_words("The Linux &amp; macOS installer works again now."), "The Linux & macOS installer works again now.")
        self.assertEqual(first_words("!!! IMPORTANT !!! - - - - -"), "")
        self.assertEqual(first_words("This release needs Node <20 or >22 to run the server correctly."), "This release needs Node <20 or >22 to run the server correctly.")
        self.assertEqual(first_words("The delete method changes in this release: It now fails without an id."), "The delete method changes in this release: It now fails without an id.")
        self.assertEqual(first_words("This release has these changes for you:\n\n- One\n\nIt also fixes the search of the web page."), "")
        self.assertEqual(first_words("This release fixes the search of the web page. The other changes are:\n\n- One"), "This release fixes the search of the web page.")
        self.assertEqual(first_words("Changelog for restic 0.20.0 (2026-11-19) ======="), "")
        self.assertEqual(first_words("!!! IMPORTANT !!! Please back up your database before upgrading to this version."), "Please back up your database before upgrading to this version.")
        self.assertEqual(first_words("!!! IMPORTANT !!! - - - - -\n\nThis release changes the schema of the users table."), "This release changes the schema of the users table.")
        self.assertEqual(first_words("## News\n\n![a](b.png)\n\n* a list of changes here now\n\nThis version fixes the login of **old** accounts. It is safe. More."), "This version fixes the login of old accounts. It is safe.")
        self.assertEqual(first_words("Thanks to all of the people who helped with this"), "")

    def test_protection_from_ddos(self):
        for title, wanted in {"DDoS Protection is blocking a lot of requests": "attack", "DDoS Protection has started kicking in": "attack", "DDoS protection is not enabled for shop": "misconfiguration", "Network issue of the DDoS Protection Services": "unreachable"}.items():
            self.assertEqual(kind({"source": "x", "title": title, "summary": ""})[0], wanted, title)

    def test_templates_of_percona(self):
        template = """
templates:
  - name: pmm_mysql_down
    summary: MySQL down
    params:
      - name: threshold
        value: 80
    annotations:
      summary: MySQL down ({{ $labels.service_name }})
      description: |-
        MySQL {{ $labels.service_name }} is down, more than [[ .threshold ]]%.

        Remediation steps:
          1. Look at the log.
"""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "mysql_down.yml").write_text(template)
            down = "MySQL {{ $labels.service_name }} is down, more than 80%."
            self.assertEqual(list(percona(Path(folder))), [("MySQL down", down), ("MySQL down ({{ $labels.service_name }})", down)])
            (Path(folder) / "mysql_down.yml").write_text(template.replace("value: 80", "value: 600").replace("is down, more than [[ .threshold ]]%.", "is above the defined threshold of [[ .threshold ]]secs. Current value is {{ $value }}secs."))
            lag = next(percona(Path(folder)))[1]
            (Path(folder) / "mysql_down.yml").write_text(template.replace("[[ .threshold ]]%.", "[[.threshold]]%. VALUE = {{ $value }}").replace("    params:", "    expr: mysql_up == bool 0\n    params:"))
            self.assertEqual(next(percona(Path(folder)))[1], "MySQL {{ $labels.service_name }} is down, more than 80%. VALUE = 1")
            for without in ("", "        value: null\n"):
                (Path(folder) / "mysql_down.yml").write_text(template.replace("        value: 80\n", without))
                self.assertIn("more than [[ .threshold ]]%", next(percona(Path(folder)))[1])
            self.assertGreater(int(re.search(r"is (\d+)secs", fill(lag, lag))[1]), 600)


if __name__ == "__main__":
    unittest.main()
