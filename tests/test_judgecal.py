import json, subprocess, sys, unittest
from dataclasses import replace
from judgecal import *

class JudgeTests(unittest.TestCase):
    def test_dataset(self):
        d=dataset()
        self.assertEqual(d,dataset())
        families={k:{r.family for r in v} for k,v in d.items()}
        self.assertFalse(families["train"] & families["test"])
        self.assertFalse(families["dev"] & families["test"])
        self.assertFalse(families["dev"] & families["train"])
        allrows=sum(d.values(),[])
        self.assertEqual(len(set(x.id for x in allrows)),360)
        self.assertTrue(all(row.a!=row.b for row in allrows))
    def test_swap(self):
        for row in dataset()["test"]:
            rev=replace(row,a=row.b,b=row.a,gold="B" if row.gold=="A" else "A")
            p=records([row],"sym")[0]["p"]
            q=records([rev],"sym")[0]["p"]
            self.assertAlmostEqual(p+q,1)
    def test_position_prior(self):
        row=Pair("test","example","prompt","equal","equal","A")
        self.assertEqual(predict(records([row],"single")[0]["p"]),"A")
        self.assertIsNone(records([row],"sym")[0]["choice"])
    def test_confidence(self):
        r=[dict(gold="A",p=.8,choice="A",confidence=.8,consistent=True,orientation_a="A",orientation_b="A")]
        m=metrics(r)
        self.assertAlmostEqual(m["brier"],.04)
        self.assertAlmostEqual(m["ece"],.2)
        self.assertEqual(m["selective_risk"],0)
        self.assertIsNone(metrics(r,.9)["selective_risk"])
    def test_manifest(self):
        r=make_report()
        self.assertEqual(r["manifest"]["dataset_sha256"], "b3791ff361097fc8ab5ba01c2b19565e9f362a65c5ad2524a168aab3a1e0636b")
        self.assertEqual(r["temperature"],fit_temperature(dataset()["train"]))
        self.assertEqual(r["threshold"],choose_threshold(records(dataset()["dev"],"sym",r["temperature"])))
    def test_cli(self):
        result=subprocess.check_output([sys.executable,"judgecal.py"],text=True)
        self.assertEqual(json.loads(result),json.loads(json.dumps(make_report())))
if __name__=="__main__": unittest.main()
