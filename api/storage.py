import pandas as pd

# Uploaded raw CSVs keyed by UUID
csv_store: dict[str, pd.DataFrame] = {}

# Processed/feature-engineered datasets
# Each entry: {"df": pd.DataFrame, "data_type": str, ...extra metadata}
dataset_store: dict[str, dict] = {}

# Historical aggregation stores keyed by train dataset id
agg_store_registry: dict[str, dict] = {}

# Trained model registry — last trained models + agg_store (global slot)
# Structure: {"models": dict, "agg_store": dict}
model_registry_store: dict = {}
