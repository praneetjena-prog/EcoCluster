import sys
from pathlib import Path

import joblib
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train_forecaster import TOTAL_DAYS, TRAIN_RATIO, build_dataset


def inspect_model(name: str, model, X_train, y_train, X_test, y_test, unit: str) -> None:
    train_mae = mean_absolute_error(y_train, model.predict(X_train))
    test_mae = mean_absolute_error(y_test, model.predict(X_test))

    print(f"\n=== {name} ===")
    print(f"Train MAE: {train_mae:.2f} {unit} | Test MAE: {test_mae:.2f} {unit} | Gap: {test_mae - train_mae:+.2f} {unit}")

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=42,
    )

    ranked = sorted(
        zip(X_test.columns, perm.importances_mean),
        key=lambda x: x[1],
        reverse=True,
    )
    print("Top 6 Features (MAE increase when shuffled):")
    for feat, delta in ranked[:6]:
        print(f"  {feat:<18} +{delta:.2f} {unit}")


def main() -> None:
    artifact = joblib.load("models/forecaster.joblib")
    twb_features = artifact["twb_features"]
    ci_features = artifact["ci_features"]

    df = build_dataset()
    split_hour = int(TOTAL_DAYS * 24 * TRAIN_RATIO)
    train_df = df[df["hour"] < split_hour]
    test_df = df[df["hour"] >= split_hour]

    inspect_model(
        "Wet-Bulb Temperature (Twb)",
        artifact["twb_model"],
        train_df[twb_features], train_df["target_twb"],
        test_df[twb_features], test_df["target_twb"],
        "C",
    )
    inspect_model(
        "Grid Carbon Intensity (CI)",
        artifact["ci_model"],
        train_df[ci_features], train_df["target_ci"],
        test_df[ci_features], test_df["target_ci"],
        "g/kWh",
    )


if __name__ == "__main__":
    main()