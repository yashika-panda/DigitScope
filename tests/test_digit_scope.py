import tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from app import create_app,app
from model import ModelLab
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.lab=ModelLab()
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=Path(self.tmp.name)/"test.sqlite"
        self.client=TestClient(create_app(self.path,self.lab))
    def tearDown(self):self.client.close();self.tmp.cleanup()
    def test_metrics_and_selection(self):
        m=self.client.get("/api/metrics").json()
        self.assertEqual(m["total"],1797);self.assertEqual(m["train"]+m["validation"]+m["test"],1797)
        self.assertEqual(m["selected"],max(m["models"],key=lambda r:r["validation_f1"])["name"])
        for r in m["models"]:
            self.assertEqual(sum(map(sum,r["confusion"])),m["test"])
            self.assertGreater(r["test_accuracy"],.9)
    def test_sample_and_predict(self):
        x=self.client.get("/api/sample?digit=3").json()
        self.assertEqual(x["label"],3)
        r=self.client.post("/api/predict",json={"pixels":x["pixels"],"source":"test sample"}).json()
        self.assertEqual(len(r["probabilities"]),10);self.assertAlmostEqual(sum(r["probabilities"]),1)
        self.assertEqual(len(r["importance"]),64);self.assertEqual(len(r["examples"]),3)
        self.assertTrue(r["id"])
    def test_input_checks(self):
        for data in [[0]*64,[-1]*64,[2]*64,[.5]*63]:
            self.assertIn(self.client.post("/api/predict",json={"pixels":data}).status_code,(400,422))
        self.assertEqual(self.client.get("/api/sample?digit=10").status_code,400)
    def test_feedback_and_persistence(self):
        p=self.lab.sample(7)
        r=self.client.post("/api/predict",json={"pixels":p["pixels"]}).json()
        self.assertEqual(self.client.post("/api/feedback/"+r["id"],json={"label":7}).status_code,200)
        reopened=TestClient(create_app(self.path,self.lab))
        m=reopened.get("/api/monitor").json()
        self.assertEqual(m["total"],1);self.assertEqual(m["labeled"],1)
        self.assertEqual(m["feedback_accuracy"],int(r["digit"]==7))
        self.assertEqual(reopened.post("/api/feedback/missing",json={"label":1}).status_code,404);reopened.close()
    def test_review_and_explanations(self):
        r=self.lab.predict([1]*64)
        self.assertTrue(r["review"])
        self.assertIn("Far from training examples",r["reasons"])
    def test_frontend_and_docs(self):
        self.assertIn("DigitScope",self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code,200)
        self.assertEqual(self.client.get("/docs").status_code,200)
if __name__=="__main__":unittest.main()
