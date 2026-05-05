"""
Standalone training script. Run with: python scripts/train.py
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ml.trainer import ModelTrainer


def main():
    print("\n🧠 AtmosphereML — Model Training\n")
    trainer = ModelTrainer()
    results = trainer.train()

    print("\n📊 Final Results Summary:")
    print("-" * 50)
    for name, metrics in results.items():
        print(f"  {name}:")
        print(f"    Accuracy:  {metrics['accuracy']:.4f}")
        print(f"    F1 Score:  {metrics['f1_score']:.4f}")
        print(f"    CV Mean:   {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
        print(f"    Train Time: {metrics['train_time']:.2f}s")
    print("-" * 50)
    print("✅ Training complete.\n")


if __name__ == "__main__":
    main()