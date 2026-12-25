import argparse
import importlib.util
import json
import tempfile
import unittest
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


if __name__=="__main__": unittest.main()
