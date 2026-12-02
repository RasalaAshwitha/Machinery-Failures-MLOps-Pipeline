
"""
Feature engineering module.

Creates five engineered features, validates the required input columns,
selects the exact 24 model features, and separates the target.

Used by both training and Streamlit prediction.
"""

from pathlib import Path

import pandas as pd


# ============================================================
# FILE PATHS
# ============================================================

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")

Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")


# ============================================================
# TARGET
# ============================================================

TARGET = "Failure_Within_7_Days"


# ============================================================
# EXACT 24 MODEL FEATURES
# Keep this order unchanged after model training.
# ============================================================

SELECTED_FEATURES = [
    "num__Operational_Hours",
    "Operational_Stress_Score",
    "num__Temperature_C",
    "num__Vibration_mms",
    "cat__Machine_Type_CNC_Mill",
    "cat__Machine_Type_Carton_Former",
    "cat__Machine_Type_Robot_Arm",
    "Sensor_Stress_Score",
    "num__Sound_dB",
    "cat__Machine_Type_Forklift_Electric",
    "Maintenance_Risk_Score",
    "Error_Activity_Score",
    "cat__AI_Supervision_True",
    "num__AI_Override_Events",
    "num__Coolant_Level_pct",
    "num__Power_Consumption_kW",
    "num__Installation_Year",
    "cat__Machine_Type_Laser_Cutter",
    "num__Last_Maintenance_Days_Ago",
    "num__Failure_History_Count",
    "num__Maintenance_History_Count",
    "num__Error_Codes_Last_30_Days",
    "num__Oil_Level_pct",
    "Resource_Depletion_Score",
]


# ============================================================
# REQUIRED NUMERIC SOURCE COLUMNS
# ============================================================

SOURCE_COLUMNS = [
    "num__Temperature_C",
    "num__Vibration_mms",
    "num__Sound_dB",
    "num__Power_Consumption_kW",
    "num__Oil_Level_pct",
    "num__Coolant_Level_pct",
    "num__Operational_Hours",
    "num__Error_Codes_Last_30_Days",
    "num__AI_Override_Events",
    "num__Last_Maintenance_Days_Ago",
    "num__Failure_History_Count",
    "num__Maintenance_History_Count",
]


# ============================================================
# INSTALLATION YEAR COLUMN HANDLING
# ============================================================

INSTALLATION_YEAR_COLUMN = "num__Installation_Year"

INSTALLATION_YEAR_ALTERNATIVES = [
    "Installation_Year",
    "installation_year",
    "installation year",
]


def normalize_installation_year(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure the installation year uses the exact column name expected
    by the trained model.

    If the column exists under another known name, rename it.
    If it does not exist at all, raise a clear error.
    """

    df = df.copy()

    if INSTALLATION_YEAR_COLUMN in df.columns:
        return df

    for alternative in INSTALLATION_YEAR_ALTERNATIVES:
        if alternative in df.columns:
            df = df.rename(
                columns={alternative: INSTALLATION_YEAR_COLUMN}
            )
            return df

    raise ValueError(
        "\nInstallation Year column is missing.\n"
        f"Expected column: '{INSTALLATION_YEAR_COLUMN}'\n"
        "Also checked: "
        f"{INSTALLATION_YEAR_ALTERNATIVES}\n"
        f"Available columns: {list(df.columns)}\n"
        "Check your training dataset and Streamlit input columns."
    )


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the five engineered features.

    The same calculations are used during training and inference.
    """

    df = df.copy()

    # Validate source columns
    missing = [
        column
        for column in SOURCE_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Cannot create engineered features. "
            f"Missing source columns: {missing}"
        )

    # Validate installation year
    df = normalize_installation_year(df)

    # Convert required numeric columns safely
    numeric_columns = SOURCE_COLUMNS + [
        INSTALLATION_YEAR_COLUMN
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Installation year must contain a valid value
    if df[INSTALLATION_YEAR_COLUMN].isna().any():
        raise ValueError(
            "Installation Year contains missing or non-numeric values. "
            "Please provide a valid standardized installation year."
        )

    # Validate other source columns
    missing_numeric = [
        column
        for column in SOURCE_COLUMNS
        if df[column].isna().any()
    ]

    if missing_numeric:
        raise ValueError(
            "Missing or non-numeric values found in source columns: "
            f"{missing_numeric}"
        )

    # --------------------------------------------------------
    # 1. SENSOR STRESS SCORE
    # --------------------------------------------------------

    df["Sensor_Stress_Score"] = (
        df["num__Temperature_C"]
        + df["num__Vibration_mms"]
        + df["num__Sound_dB"]
    ) / 3

    # --------------------------------------------------------
    # 2. RESOURCE DEPLETION SCORE
    # --------------------------------------------------------

    df["Resource_Depletion_Score"] = (
        df["num__Power_Consumption_kW"]
        + df["num__Oil_Level_pct"]
        + df["num__Coolant_Level_pct"]
    ) / 3

    # --------------------------------------------------------
    # 3. OPERATIONAL STRESS SCORE
    # --------------------------------------------------------

    df["Operational_Stress_Score"] = (
        df["num__Operational_Hours"]
        + df["num__Temperature_C"]
        + df["num__Vibration_mms"]
    ) / 3

    # --------------------------------------------------------
    # 4. ERROR ACTIVITY SCORE
    # --------------------------------------------------------

    df["Error_Activity_Score"] = (
        df["num__Error_Codes_Last_30_Days"]
        + df["num__AI_Override_Events"]
    ) / 2

    # --------------------------------------------------------
    # 5. MAINTENANCE RISK SCORE
    # --------------------------------------------------------

    df["Maintenance_Risk_Score"] = (
        df["num__Last_Maintenance_Days_Ago"]
        + df["num__Failure_History_Count"]
        - df["num__Maintenance_History_Count"]
    ) / 3

    return df


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_selected_features(df: pd.DataFrame) -> None:
    """
    Check whether all 24 model features are available.
    """

    missing = [
        column
        for column in SELECTED_FEATURES
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "\nRequired model features are missing:\n"
            f"{missing}\n\n"
            "Check the input dataset and the column names."
        )

    invalid = [
        column
        for column in SELECTED_FEATURES
        if not pd.api.types.is_numeric_dtype(df[column])
    ]

    if invalid:
        raise ValueError(
            "The following model features must be numeric: "
            f"{invalid}"
        )

    if df[SELECTED_FEATURES].isna().any().any():
        missing_values = (
            df[SELECTED_FEATURES]
            .columns[
                df[SELECTED_FEATURES].isna().any()
            ]
            .tolist()
        )

        raise ValueError(
            "Missing values found in model features: "
            f"{missing_values}"
        )


# ============================================================
# TRANSFORM TRAIN / TEST DATA
# ============================================================

def transform_split(input_path):
    """
    Load a processed dataset, engineer features,
    validate the 24 selected features, and separate target.
    """

    data = pd.read_csv(input_path)

    if TARGET not in data.columns:
        raise ValueError(
            f"Target '{TARGET}' missing in {input_path}"
        )

    # Feature engineering
    data = add_engineered_features(data)

    # Validate all selected features
    validate_selected_features(data)

    # Select features in exact training order
    X = data[SELECTED_FEATURES].copy()

    # Separate target
    y = data[TARGET].astype(int)

    return X, y


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nStarting feature engineering...")

    X_train, y_train = transform_split(TRAIN_INPUT)

    X_test, y_test = transform_split(TEST_INPUT)

    # Create output directory
    X_TRAIN_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save training features
    X_train.to_csv(
        X_TRAIN_PATH,
        index=False
    )

    # Save testing features
    X_test.to_csv(
        X_TEST_PATH,
        index=False
    )

    # Save targets
    y_train.to_frame(
        name=TARGET
    ).to_csv(
        Y_TRAIN_PATH,
        index=False
    )

    y_test.to_frame(
        name=TARGET
    ).to_csv(
        Y_TEST_PATH,
        index=False
    )

    print("\nFeature engineering completed successfully.")

    print(f"Training features: {X_train.shape}")
    print(f"Testing features: {X_test.shape}")

    print(f"Selected features: {len(SELECTED_FEATURES)}")

    print("\nSelected feature names:")

    for index, feature in enumerate(
        SELECTED_FEATURES,
        start=1
    ):
        print(f"{index}. {feature}")

    print(
        f"\nSaved files under: {X_TRAIN_PATH.parent}"
    )


if __name__ == "__main__":
    main()
