from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from intent_engine.data import write_synthetic_dataset

if __name__ == "__main__":
    frame = write_synthetic_dataset(PROJECT_ROOT / "data" / "synthetic_student_intent.csv", 30_000, 42)
    print(f"Wrote {len(frame):,} synthetic snapshots.")
    print(f"Generated positive outcome rate: {frame['booking_within_14d'].mean():.2%}")
