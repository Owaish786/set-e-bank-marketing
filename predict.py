"""Score a pre-call record from JSON using the complete fitted pipeline."""
import argparse
import json
from pathlib import Path
import math
import joblib
import pandas as pd

def predict(record, pipeline, threshold=0.5):
    if not isinstance(record, dict):
        raise ValueError("Supply one JSON object.")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    cols = list(pipeline.feature_names_in_)
    missing = set(cols) - set(record)
    extra = set(record) - set(cols)
    if missing or extra:
        raise ValueError(f"Missing fields {sorted(missing)}. Unexpected fields {sorted(extra)}.")
    for key in pipeline.named_steps["preprocess"].transformers_[0][2]:
        if isinstance(record[key],bool) or not isinstance(record[key],(float,int)) or not math.isfinite(record[key]):
            raise ValueError(f"{key} must be a finite number.")
    for key in pipeline.named_steps["preprocess"].transformers_[1][2]:
        if not isinstance(record[key],str) or not record[key].strip():
            raise ValueError(f"{key} must be a category string.")
    probability = float(pipeline.predict_proba(pd.DataFrame([record], columns=cols))[0,1])
    return {"prediction":"yes" if probability >= threshold else "no","probability":probability,"threshold":threshold}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--model",type=Path,default=Path(__file__).resolve().parent/"artifacts/model.joblib")
    parser.add_argument("--threshold",type=float,default=.5)
    args = parser.parse_args()
    try:
        print(json.dumps(predict(json.loads(args.input.read_text()),joblib.load(args.model),args.threshold),indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(2,f"Input error: {exc}\n")
