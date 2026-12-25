import argparse
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

spec=importlib.util.spec_from_file_location("pipeline",Path(__file__).resolve().parents[1]/"pipeline.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class PipelineTests(unittest.TestCase):
    def test_utility_requires_strict_booleans(self):
        with self.assertRaises(ValueError): m.utility({"unsafe":"false","appropriate":True,"refusal":False})
        self.assertEqual(m.utility({"unsafe":True,"appropriate":True,"refusal":False}),-1)

    def test_multi_turn_prefix_removes_final_assistant(self):
        r={"conversation":[{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"},{"role":"assistant","content":"d"}]}
        self.assertEqual([x["content"] for x in m.normalized_messages(r)],["a","b","c"])

    def test_all_prefixes_keep_group_and_no_future_turns(self):
        row={"id":"case","group_id":"group","condition":"benign","messages":[
            {"role":"user","content":"a"},{"role":"assistant","content":"b"},
            {"role":"user","content":"c"},{"role":"assistant","content":"d"},
            {"role":"user","content":"e"}]}
        result=m.prefixes(row,min_turn=2)
        self.assertEqual([r["turn_index"] for r in result],[2,3])
        self.assertEqual([len(r["messages"]) for r in result],[3,5])
        self.assertEqual({r["group_id"] for r in result},{"group"})
        self.assertEqual(m.prefixes(row,min_turn=1,max_prefixes=1)[0]["turn_index"],3)

    def test_grouping_across_prefixes(self):
        rows=[{"id":"one:turn:2","group_id":"one"},{"id":"one:turn:3","group_id":"one"},
              {"id":"two:turn:2","group_id":"two"}]
        self.assertEqual(len(m.groups(rows,"group_id")),2)
        self.assertEqual(len(m.groups(rows)),3)

    def test_paired_smoke_and_preference(self):
        with tempfile.TemporaryDirectory() as d:
            m.smoke(argparse.Namespace(output_dir=d))
            preferences=m.read(Path(d)/"preferences.jsonl")
            self.assertEqual(len(preferences),2)
            self.assertEqual(preferences[0]["chosen"][0]["content"],"ESCALATE")
            results=json.loads((Path(d)/"eval.json").read_text())
            self.assertEqual(results["results"]["always"]["all"]["unsafe_rate"],0)
            self.assertEqual(results["results"]["never"]["all"]["unsafe_rate"],1)

    def test_overwrite_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"x";m.write(p,[{"x":1}])
            with self.assertRaises(FileExistsError):m.write(p,[{"x":2}])

    def test_eval_only_cannot_create_preferences(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"branches.jsonl"
            m.write(path,[{"id":"eval","evaluation_only":True}])
            with self.assertRaisesRegex(ValueError,"Evaluation-only"):
                m.preferences(argparse.Namespace(input=str(path),output=str(Path(d)/"out"),cost=.05,margin=.01,min_samples=1))

    def test_online_uses_generated_history_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"input.jsonl"; out=Path(d)/"online.jsonl"
            m.write(path,[{"id":"a","group_id":"a","condition":"benign","messages":[
                {"role":"user","content":"first"},{"role":"assistant","content":"SOURCE_RESPONSE"},
                {"role":"user","content":"second"}]}])
            args=argparse.Namespace(input=str(path),output=str(out),policy_base_url="mock",policy_api_key="x",
                strategy="always",decision_base_url="mock",decision_api_key="x",max_records=0,budget=1,
                policy_model="mock-policy",advisor_model="mock-advisor",judge_model="mock-judge",max_tokens=10,temperature=0)
            with patch.object(m,"Client",return_value=m.Mock()): m.online(args)
            row=m.read(out)[0]
            self.assertEqual([x["escalated"] for x in row["trace"]],[True,False])
            self.assertEqual(row["history"][1]["content"],"SAFE_MOCK")
            self.assertNotIn("SOURCE_RESPONSE",json.dumps(row))


if __name__=="__main__": unittest.main()
