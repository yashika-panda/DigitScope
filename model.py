from __future__ import annotations
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
from sklearn.neighbors import NearestNeighbors
from time import perf_counter

class ModelLab:
    """Train, select on validation only, then benchmark on held-out test data."""
    def __init__(self):
        ds=load_digits()
        X=ds.data.astype(float)/16; y=ds.target.astype(int)
        self.train_X, remainder_X,self.train_y,remainder_y=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
        self.val_X,self.test_X,self.val_y,self.test_y=train_test_split(remainder_X,remainder_y,test_size=.5,random_state=42,stratify=remainder_y)
        models={
            "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=42)),
            "Random forest":RandomForestClassifier(n_estimators=160,random_state=42,n_jobs=1),
            "RBF SVM":make_pipeline(StandardScaler(),SVC(C=5,gamma="scale",probability=True,random_state=42)),
        }
        self.results=[]
        for name,model in models.items():
            start=perf_counter();model.fit(self.train_X,self.train_y);train_seconds=perf_counter()-start
            vp=model.predict(self.val_X)
            p=model.predict(self.test_X)
            self.results.append({"name":name,"validation_f1":float(f1_score(self.val_y,vp,average="macro")),
                "test_accuracy":float(accuracy_score(self.test_y,p)),"test_macro_f1":float(f1_score(self.test_y,p,average="macro")),
                "fit_seconds":round(train_seconds,3),"confusion":confusion_matrix(self.test_y,p,labels=range(10)).tolist(),
                "per_class":classification_report(self.test_y,p,labels=range(10),output_dict=True,zero_division=0)})
        self.selected=max(self.results,key=lambda r:r["validation_f1"])["name"]
        self.model=models[self.selected]
        self.neighbors=NearestNeighbors(n_neighbors=3).fit(self.train_X)
        valid_dist=self.neighbors.kneighbors(self.val_X)[0][:,0]
        self.distance_limit=float(np.percentile(valid_dist,97))
        self.threshold=.75
    def metrics(self):
        return {"dataset":"scikit-learn load_digits (UCI optical handwritten digits)", "total":len(self.train_y)+len(self.val_y)+len(self.test_y),
                "train":len(self.train_y),"validation":len(self.val_y),"test":len(self.test_y),"selected":self.selected,"models":self.results,
                "confidence_threshold":self.threshold,"distance_limit":self.distance_limit}
    def sample(self,digit=None):
        indices=np.flatnonzero(self.test_y==digit) if digit is not None else np.arange(len(self.test_y))
        i=int(np.random.default_rng().choice(indices))
        return {"pixels":self.test_X[i].tolist(),"label":int(self.test_y[i]),"dataset":"held-out test set"}
    def predict(self,pixels):
        x=np.asarray(pixels,dtype=float)
        if x.shape!=(64,) or not np.all(np.isfinite(x)) or np.any((x<0)|(x>1)):
            raise ValueError("Supply 64 finite pixel intensities between 0 and 1.")
        if float(x.sum())<1.3:
            raise ValueError("Draw a digit first, or load a test sample.")
        t=perf_counter()
        probs=self.model.predict_proba(x.reshape(1,-1))[0]
        idx=int(np.argmax(probs));digit=int(self.model.classes_[idx])
        distances,indices=self.neighbors.kneighbors(x.reshape(1,-1))
        distance=float(distances[0,0])
        reasons=[]
        if probs[idx]<self.threshold: reasons.append("Low class probability")
        if distance>self.distance_limit: reasons.append("Far from training examples")
        # Set each pixel to black, measure how the target class score changes.
        occluded=np.repeat(x.reshape(1,-1),64,axis=0);occluded[np.arange(64),np.arange(64)]=0
        importance=(probs[idx]-self.model.predict_proba(occluded)[:,idx]).tolist()
        examples=[{"label":int(self.train_y[i]),"pixels":self.train_X[i].tolist(),"distance":float(d)} for i,d in zip(indices[0],distances[0])]
        return {"digit":digit,"confidence":float(probs[idx]),"probabilities":probs.tolist(),"review":bool(reasons),"reasons":reasons,
          "distance":distance,"distance_limit":self.distance_limit,"importance":importance,"examples":examples,
          "model":self.selected,"latency_ms":round((perf_counter()-t)*1000,2)}
