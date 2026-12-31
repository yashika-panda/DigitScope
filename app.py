from __future__ import annotations
import sqlite3,uuid,time
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from model import ModelLab

ROOT=Path(__file__).resolve().parent
class Input(BaseModel):
    pixels:list[float]=Field(min_length=64,max_length=64)
    source:str=Field(default="drawing",max_length=30)
class Feedback(BaseModel):
    label:int=Field(ge=0,le=9)
def create_app(path=ROOT/"data"/"monitor.sqlite3",lab=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    lab=lab or ModelLab()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY, ts REAL, digit INTEGER, confidence REAL, review INTEGER, latency REAL, distance REAL, source TEXT, label INTEGER)")
    app=FastAPI(title="DigitScope",version="1.0")
    app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
    @app.get("/")
    def index():return FileResponse(ROOT/"static"/"index.html")
    @app.get("/api/metrics")
    def metrics():return lab.metrics()
    @app.get("/api/sample")
    def sample(digit:int|None=None):
        if digit is not None and not 0<=digit<=9: raise HTTPException(400,"Choose a digit from 0 to 9.")
        return lab.sample(digit)
    @app.post("/api/predict")
    def predict(value:Input):
        try:r=lab.predict(value.pixels)
        except ValueError as e:raise HTTPException(400,str(e))
        r["id"]=uuid.uuid4().hex
        source=value.source if value.source in {"drawing","test sample","altered sample"} else "other"
        with sqlite3.connect(path) as db:
            db.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,NULL)",(r["id"],time.time(),r["digit"],r["confidence"],int(r["review"]),r["latency_ms"],r["distance"],source))
        return r
    @app.post("/api/feedback/{ident}")
    def feedback(ident:str,value:Feedback):
        with sqlite3.connect(path) as db:
            cursor=db.execute("UPDATE predictions SET label=? WHERE id=?",(value.label,ident))
        if not cursor.rowcount:raise HTTPException(404,"Prediction not found.")
        return {"saved":True}
    @app.get("/api/monitor")
    def monitor():
        with sqlite3.connect(path) as db:
            rows=db.execute("SELECT id,ts,digit,confidence,review,latency,distance,source,label FROM predictions ORDER BY ts DESC").fetchall()
        keys=("id","timestamp","digit","confidence","review","latency_ms","distance","source","label")
        data=[dict(zip(keys,r)) for r in rows];n=len(data);labeled=[r for r in data if r["label"] is not None]
        return {"total":n,"review_rate":sum(r["review"] for r in data)/n if n else None,
                "mean_confidence":sum(r["confidence"] for r in data)/n if n else None,
                "avg_latency_ms":sum(r["latency_ms"] for r in data)/n if n else None,
                "labeled":len(labeled),"feedback_accuracy":sum(r["label"]==r["digit"] for r in labeled)/len(labeled) if labeled else None,"recent":data[:30]}
    return app
app=create_app()
if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=8001)
