import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ml.fraud_model import train_models

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/sample/claims_sample.csv')
    args = p.parse_args()
    meta = train_models(args.data)
    print(json.dumps(meta, indent=2))

if __name__ == '__main__':
    main()
