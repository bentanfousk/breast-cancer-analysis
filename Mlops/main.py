import argparse

from model_pipeline import (
    prepare_data,
    train,
    evaluate,
    display_metrics,
)


def main():
    parser = argparse.ArgumentParser(description="Breast Cancer ML Pipeline")
    parser.add_argument(
        "--step",
        type=str,
        default="full",
        choices=["prepare", "train", "evaluate", "full"],
        help="Choose which part of the pipeline to run",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data.csv",
        help="Path to the input CSV dataset",
    )

    args = parser.parse_args()

    print(f"🚀 Running pipeline step: {args.step}")

    # --------------------
    # Data preparation
    # --------------------
    if args.step in ["prepare", "full"]:
        prepare_data(
            csv_path=args.data,
            models=("xgb", "svm"),
            save=True,
        )
        print("✅ Data preparation completed and artifacts saved.")

    # --------------------
    # Training
    # --------------------
    if args.step in ["train", "full"]:
        train(
            csv_path=args.data,
        )
        print("✅ Training completed and models saved.")

    # --------------------
    # Evaluation
    # --------------------
    if args.step in ["evaluate", "full"]:
        svm_results, xgb_results = evaluate()

        print("\n📊 Evaluation results:")
        display_metrics([svm_results, xgb_results])

    print("🏁 Pipeline completed.")


if __name__ == "__main__":
    main()
