import copy
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.cookiejar import CookieJar
from http.server import ThreadingHTTPServer

import pandas as pd

from claimpoint.engine import AuditData, audit, classify_value, parse_csv, recompute_history, replay_values, timestamp
from claimpoint.llm import ModelClient, ask
from claimpoint.scenarios import SCENARIOS, scenario
from claimpoint.server import Application, AuditStore, ConflictError, data_from_payload


class EvidenceTests(unittest.TestCase):
    def test_all_scenarios_and_naming_variants(self):
        for key, _, _ in SCENARIOS:
            for naming in ["named", "chinese", "abbreviation", "anonymous"]:
                with self.subTest(key=key, naming=naming):
                    data, expected = scenario(key, naming)
                    result = audit(data)
                    self.assertEqual({f["name"]: f["verdict"] for f in result["fields"]}, expected)

    def test_no_evidence_never_certifies(self):
        for key, _, _ in SCENARIOS:
            data, _ = scenario(key, evidence=False)
            self.assertTrue(all(f["verdict"] == "review" for f in audit(data)["fields"]))

    def test_names_constant_and_correlation_do_not_convict(self):
        for key in ["prior_plus_one", "constant", "collinear", "misleading_name"]:
            data, _ = scenario(key)
            self.assertEqual(audit(data)["summary"]["polluted"], 0)

    def test_partial_late_has_case_level_ratio(self):
        result = audit(scenario("partial_late")[0])["fields"][0]
        self.assertEqual(result["counts"]["violation"], 3)
        self.assertEqual(result["affected_ratio"], 3 / 8)

    def test_event_time_does_not_replace_known_time(self):
        self.assertEqual(audit(scenario("backfill")[0])["fields"][0]["verdict"], "polluted")
        self.assertEqual(audit(scenario("forecast")[0])["fields"][0]["verdict"], "legal")

    def test_partial_logs_do_not_certify_whole_field(self):
        result = audit(scenario("partial_coverage")[0])
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["fields"][0]["verdict"], "review")

    def test_zero_missingness_does_not_prove_legality(self):
        data, _ = scenario("static", evidence=False)
        self.assertEqual(audit(data)["fields"][0]["verdict"], "review")

    def test_upload_with_time_columns_preserves_time(self):
        table = "claim_id,report_time,close_time,snapshot_date,is_fraud,feature\nA,2025-01-01,2025-01-02,2025-02-01,1,3\n"
        data = data_from_payload(dict(csv=table))
        self.assertEqual(data.features, ["feature"])
        self.assertIn("report_time", data.table)
        self.assertNotIn("report_time_x", data.table)
        self.assertEqual(data.label, "is_fraud")

    def test_dictionary_timestamp_column_is_direct_evidence(self):
        data, _ = scenario("static")
        data.table["source_available_at"] = "2025-01-01"
        data.logs = None
        data.dictionary = pd.DataFrame([dict(field=data.features[0], available_at_column="source_available_at",
                                             dependencies_complete="true", evidence_ref="source column definition")])
        self.assertEqual(audit(data)["fields"][0]["verdict"], "legal")

    def test_duplicate_ids_and_headers_rejected(self):
        with self.assertRaises(ValueError):
            parse_csv("claim_id,x,x\nA,1,2\n")
        with self.assertRaises(ValueError):
            AuditData(pd.DataFrame({"claim_id": ["A", "A"], "x": [1, 2]}))

    def test_row_limit_not_silently_truncated(self):
        with self.assertRaises(ValueError):
            parse_csv("id,x\na,1\nb,2\n", max_rows=1)

    def test_invalid_dates_rejected_and_local_timezone_explicit(self):
        with self.assertRaises(ValueError):
            timestamp("not-a-date")
        self.assertEqual(timestamp("2025-01-01 08:00:00"), timestamp("2025-01-01T00:00:00Z"))

    def test_same_version_different_values_is_conflict(self):
        data, _ = scenario("static")
        duplicate = data.logs.iloc[[0]].copy()
        duplicate["value"] = 999
        data.logs = pd.concat([data.logs, duplicate], ignore_index=True)
        self.assertEqual(audit(data)["fields"][0]["counts"]["conflict"], 1)

    def test_future_and_unknown_versions_are_not_confirmed(self):
        data, _ = scenario("post_stage")
        unknown = data.logs.copy()
        unknown["version"] = "unknown-version"
        unknown["available_at"] = ""
        data.logs = pd.concat([data.logs, unknown], ignore_index=True)
        self.assertEqual(audit(data)["fields"][0]["verdict"], "review")

    def test_input_hash_changes_with_new_evidence(self):
        data, _ = scenario("static", evidence=False)
        supplemented, _ = scenario("static")
        self.assertNotEqual(data.fingerprint(), supplemented.fingerprint())

    def test_log_identity_mismatch_rejected(self):
        data, _ = scenario("static")
        data.logs.loc[0, "claim_id"] = "not-in-table"
        with self.assertRaises(ValueError):
            AuditData(data.table, data.features, logs=data.logs)

    def test_label_and_id_not_features(self):
        with self.assertRaises(ValueError):
            AuditData(pd.DataFrame({"claim_id": ["A"], "y": [1]}), features=["y"], label="y")

    def test_explicit_future_window_is_checked_without_dictionary(self):
        data, _ = scenario("future_window")
        data.dictionary = None
        self.assertEqual(audit(data)["fields"][0]["verdict"], "polluted")


class RepairTests(unittest.TestCase):
    def test_replay_uses_available_older_value(self):
        data, _ = scenario("overwritten")
        fixed = replay_values(data)
        self.assertEqual(int(fixed.iloc[0][data.features[0]]), 21)

    def test_replay_does_not_fabricate_value(self):
        data, _ = scenario("post_stage")
        self.assertTrue(replay_values(data)[data.features[0]].eq("").all())

    def test_replay_rejects_conflicting_source_versions(self):
        data, _ = scenario("static")
        other = data.logs.copy(); other["value"] = 900
        data.logs = pd.concat([data.logs, other], ignore_index=True)
        self.assertTrue(replay_values(data)[data.features[0]].eq("").all())

    def test_replay_updates_selected_version_column(self):
        data, _ = scenario("overwritten")
        data.table["value_version"] = "v2"
        data.dictionary["version_column"] = "value_version"
        fixed = replay_values(data)
        self.assertTrue(fixed["value_version"].eq("v1").all())

    def test_history_strict_event_boundary_and_original_order(self):
        table = pd.DataFrame([dict(claim_id="new", entity_id="E", report_time="2025-01-03"),
                              dict(claim_id="earlier", entity_id="E", report_time="2025-01-01")])
        history = pd.DataFrame([dict(claim_id="h", entity_id="E", event_time="2025-01-01", label_available_at="2025-01-01", label=1)])
        self.assertEqual(list(recompute_history(table, history).history_count_pit), [1, 0])

    def test_history_excludes_future_labels_and_current_case(self):
        table = pd.DataFrame([dict(claim_id="now", entity_id="E", report_time="2025-01-10")])
        history = pd.DataFrame([
            dict(claim_id="old", entity_id="E", event_time="2025-01-01", label_available_at="2025-01-02", label=0),
            dict(claim_id="late", entity_id="E", event_time="2025-01-01", label_available_at="2025-02-01", label=1),
            dict(claim_id="now", entity_id="E", event_time="2025-01-01", label_available_at="2025-01-02", label=1),
        ])
        out = recompute_history(table, history)
        self.assertEqual(out.iloc[0].history_count_pit, 1)
        self.assertEqual(out.iloc[0].history_rate_pit, 0)

    def test_empty_history_not_assumed_zero_fraud(self):
        table = pd.DataFrame([dict(claim_id="n", entity_id="E", report_time="2024-01-01")])
        history = pd.DataFrame([dict(claim_id="h", entity_id="E", event_time="2025-01-01", label_available_at="2025-01-02", label=1)])
        self.assertTrue(pd.isna(recompute_history(table, history).iloc[0].history_rate_pit))


class RevisionTests(unittest.TestCase):
    def test_owner_isolation_and_revision_history(self):
        store = AuditStore()
        data, _ = scenario("static", "anonymous", False)
        first = store.create("judge", data)
        with self.assertRaises(KeyError):
            store.get("demo", first["audit_id"])
        full, _ = scenario("static", "anonymous", True)
        second = store.supplement("judge", first["audit_id"], 1, full.dictionary, full.logs)
        self.assertEqual(second["fields"][0]["verdict"], "legal")
        self.assertEqual(store.get("judge", first["audit_id"], 1)[1]["fields"][0]["verdict"], "review")
        self.assertEqual(len(store.history("judge", first["audit_id"])), 2)
        with self.assertRaises(ConflictError):
            store.supplement("judge", first["audit_id"], 1, full.dictionary)

    def test_expiration_and_unique_sessions(self):
        store = AuditStore(ttl=1)
        one = store.create("a", scenario("static")[0]); two = store.create("a", scenario("static")[0])
        self.assertNotEqual(one["audit_id"], two["audit_id"])
        store.items[one["audit_id"]]["created"] -= 5
        with self.assertRaises(KeyError):
            store.get("a", one["audit_id"])


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.result = audit(scenario("post_stage")[0])

    def client(self, transport):
        return ModelClient(base_url="https://test.invalid/v1", api_key="test-only", model="test-model", transport=transport)

    def test_tool_call_and_reference_validation(self):
        payloads = []
        def transport(payload):
            payloads.append(copy.deepcopy(payload))
            if len(payloads) == 1:
                message = dict(role="assistant", content=None, tool_calls=[dict(id="t1", type="function", function=dict(name="get_field_evidence", arguments=json.dumps({"field": "candidate_value"})))])
            else:
                message = dict(role="assistant", content=json.dumps(dict(answer="已有写入记录显示晚于决策时点。", evidence_refs=["value_log.csv:2"], questions=[])))
            return dict(choices=[dict(message=message)], usage=dict(prompt_tokens=10, completion_tokens=5))
        output = ask(self.result, "为什么？", client=self.client(transport))
        self.assertEqual(output["mode"], "llm_explanation")
        self.assertEqual(output["calls"], 2)
        self.assertEqual(self.result["fields"][0]["verdict"], "polluted")
        self.assertEqual(payloads[1]["messages"][-1]["role"], "tool")

    def test_provider_failure_keeps_deterministic_verdict(self):
        def failing(_):
            raise TimeoutError("test timeout")
        out = ask(self.result, "解释", client=self.client(failing))
        self.assertEqual(out["mode"], "model_unavailable")
        self.assertNotIn("test-only", json.dumps(out))
        self.assertEqual(self.result["fields"][0]["verdict"], "polluted")

    def test_disallowed_tool_is_never_executed(self):
        def malicious(_):
            return dict(choices=[dict(message=dict(role="assistant", tool_calls=[dict(id="x", function=dict(name="execute_python", arguments="{}"))]))])
        self.assertEqual(ask(self.result, "解释", client=self.client(malicious))["mode"], "model_unavailable")

    def test_unverified_free_answer_rejected(self):
        client = self.client(lambda _: dict(choices=[dict(message=dict(content='{"answer":"all legal","evidence_refs":[],"questions":[]}'))]))
        self.assertEqual(ask(self.result, "解释", client=client)["mode"], "model_unavailable")

    def test_configuration_absent_is_truthfully_reported(self):
        out = ask(self.result, "解释", client=ModelClient(base_url="", api_key="", model=""))
        self.assertEqual(out["model_status"], "not_configured")
        self.assertEqual(out["calls"], 0)
        self.assertIn("candidate_value", out["answer"])
        self.assertIn("value_log.csv:2", out["evidence_refs"])


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = Application(passwords={"judge": "judge-test", "demo": "demo-test"},
                              model_client=ModelClient(base_url="", api_key="", model=""))
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), cls.app.handler())
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.thread.start()
        cls.url = "http://127.0.0.1:" + str(cls.server.server_port)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()

    def opener(self, user):
        jar = CookieJar()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), urllib.request.HTTPCookieProcessor(jar))
        self.request(opener, "/api/login", dict(user=user, password=user + "-test"))
        return opener

    def request(self, opener, path, body=None):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=15) as response:
            return json.loads(response.read())

    def test_real_http_users_cannot_access_each_others_upload(self):
        judge, demo = self.opener("judge"), self.opener("demo")
        first = self.request(judge, "/api/case", dict(key="post_stage"))
        second = self.request(demo, "/api/case", dict(key="prior_plus_one"))
        with self.assertRaises(urllib.error.HTTPError) as exc:
            self.request(demo, "/api/audit?id=" + first["audit_id"])
        self.assertEqual(exc.exception.code, 404)
        with self.assertRaises(urllib.error.HTTPError):
            self.request(demo, "/api/ask", dict(audit_id=first["audit_id"], question="解释"))
        self.assertNotEqual(first["audit_id"], second["audit_id"])

    def test_failed_login_and_auth_required(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for path, body in [("/api/me", None), ("/api/login", dict(user="judge", password="wrong"))]:
            with self.assertRaises(urllib.error.HTTPError) as exc:
                self.request(opener, path, body)
            self.assertEqual(exc.exception.code, 401)

    def test_upload_and_historical_version_via_http(self):
        opener = self.opener("judge")
        data, _ = scenario("static", "anonymous")
        first = self.request(opener, "/api/upload", dict(csv=data.table.to_csv(index=False)))
        second = self.request(opener, "/api/evidence", dict(audit_id=first["audit_id"], expected_version=1,
                         dictionary_csv=data.dictionary.to_csv(index=False), log_csv=data.logs.to_csv(index=False)))
        self.assertEqual(second["summary"]["legal"], 1)
        old = self.request(opener, "/api/audit?id=" + first["audit_id"] + "&version=1")
        self.assertEqual(old["summary"]["review"], 1)


if __name__ == "__main__":
    unittest.main()
