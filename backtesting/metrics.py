"""metrics.py - helper metrics for backtesting."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def classification_metrics(y_true, y_pred, y_proba=None):
    out={}
    try:
        out["accuracy"]=float(accuracy_score(y_true, y_pred))
    except Exception:
        out["accuracy"]=None
    try:
        out["precision"]=float(precision_score(y_true, y_pred, zero_division=0))
    except Exception:
        out["precision"]=None
    try:
        out["recall"]=float(recall_score(y_true, y_pred, zero_division=0))
    except Exception:
        out["recall"]=None
    try:
        out["f1"]=float(f1_score(y_true, y_pred, zero_division=0))
    except Exception:
        out["f1"]=None
    try:
        if y_proba is not None and len(np.unique(y_true))>1:
            out["roc_auc"]=float(roc_auc_score(y_true, y_proba))
        else:
            out["roc_auc"]=None
    except Exception:
        out["roc_auc"]=None
    return out

def return_metrics(actual_gains, invested_mask):
    """Actual listing gains for invested set."""
    if len(actual_gains)==0 or np.sum(invested_mask)==0:
        return {"avg_gain":None,"median_gain":None,"total_return":None,"avg_per_ipo":None,"best":None,"worst":None,"success_rate":None}
    selected = np.array(actual_gains)[np.array(invested_mask, dtype=bool)]
    return {
        "avg_gain": float(np.mean(selected)) if len(selected)>0 else None,
        "median_gain": float(np.median(selected)) if len(selected)>0 else None,
        "total_return": float(np.sum(selected)),
        "avg_per_ipo": float(np.mean(selected)) if len(selected)>0 else None,
        "best": float(np.max(selected)) if len(selected)>0 else None,
        "worst": float(np.min(selected)) if len(selected)>0 else None,
        "success_rate": float(np.mean(selected>0)) if len(selected)>0 else None,
    }
