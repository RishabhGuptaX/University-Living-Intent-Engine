from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from intent_engine.train import train_and_evaluate

if __name__ == "__main__":
    result = train_and_evaluate(n_rows=30_000, seed=42, output_dir=PROJECT_ROOT)
    metrics = result["metrics"]
    print("\nTraining completed.")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"\nDataset: {result['dataset_path']}")
    print(f"Model:   {result['model_path']}")
