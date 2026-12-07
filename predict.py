import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import joblib
import pandas as pd

FEATURES=["concurrent_sessions","uplink_utilization","available_capacity","packet_loss",
          "background_traffic","access_point_load","redundancy_available","exam_session"]

def main():
    p=argparse.ArgumentParser(description="Predict network latency breaches from a CSV.")
    p.add_argument("--input",required=True,help="Input CSV path")
    p.add_argument("--output",required=True,help="Output CSV path")
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    model=joblib.load(root/"models"/"final_model_pipeline.pkl")
    df=pd.read_csv(args.input)
    missing=[c for c in FEATURES if c not in df.columns]
    if missing: raise ValueError(f"Missing required columns: {missing}")
    if ((df.packet_loss<0)|(df.packet_loss>8)).any(): raise ValueError("packet_loss must be in [0,8]")
    if (df.available_capacity<=0).any(): raise ValueError("available_capacity must be positive")
    ids=df["record_id"] if "record_id" in df else pd.Series([f"ROW_{i+1}" for i in range(len(df))])
    pred=model.predict(df[FEATURES]).astype(int)
    out=pd.DataFrame({"record_id":ids,"prediction":pred})
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.output,index=False)
    print(f"Saved {len(out)} predictions to {args.output}")
if __name__=="__main__": main()
