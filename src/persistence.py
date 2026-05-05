import json
import pickle
from pathlib import Path

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

# File-extension convention per model type
_EXT = {
    "lgbm": ".lgbm",
    "xgb": ".xgb",
    "catboost": ".cbm",
    "store": ".pkl",
}


def _model_type(model) -> str:
    if isinstance(model, lgb.Booster):
        return "lgbm"
    if isinstance(model, xgb.Booster):
        return "xgb"
    if isinstance(model, CatBoostRegressor):
        return "catboost"
    raise TypeError(f"Unsupported model type: {type(model)}")


# ---------------------------------------------------------------------------
# Single-model save / load
# ---------------------------------------------------------------------------


def save_model(model, path: str | Path) -> Path:
    """Save a single trained model.  The correct format is chosen automatically.

    Parameters
    ----------
    model : lgb.Booster | xgb.Booster | CatBoostRegressor
    path  : destination file path (extension is appended / corrected automatically)

    Returns
    -------
    Path  the actual file written
    """
    path = Path(path)
    mtype = _model_type(model)
    # enforce the canonical extension
    path = path.with_suffix(_EXT[mtype])
    path.parent.mkdir(parents=True, exist_ok=True)

    if mtype == "lgbm":
        model.save_model(str(path))
    elif mtype == "xgb":
        model.save_model(str(path))
    elif mtype == "catboost":
        model.save_model(str(path))

    return path


def load_model(path: str | Path):
    """Load a single model from disk.  The type is inferred from the extension.

    Parameters
    ----------
    path : file written by :func:`save_model`

    Returns
    -------
    lgb.Booster | xgb.Booster | CatBoostRegressor
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    ext = path.suffix.lower()

    if ext == _EXT["lgbm"]:
        return lgb.Booster(model_file=str(path))
    if ext == _EXT["xgb"]:
        model = xgb.Booster()
        model.load_model(str(path))
        return model
    if ext == _EXT["catboost"]:
        model = CatBoostRegressor()
        model.load_model(str(path))
        return model

    raise ValueError(
        f"Cannot infer model type from extension {ext!r}. "
        f"Expected one of {list(_EXT.values())[:-1]}"
    )


# ---------------------------------------------------------------------------
# Batch save / load for the full experiment dict
# ---------------------------------------------------------------------------


def save_experiment(
    models: dict,
    output_dir: str | Path,
    run_name: str = "experiment",
) -> Path:
    """Save every model in *models* to *output_dir/<run_name>/*.

    A manifest JSON is also written so :func:`load_experiment` can reconstruct
    the exact dict without guessing file names.

    Parameters
    ----------
    models     : dict returned by ``build_experiment``  {key: model}
    output_dir : directory to write into
    run_name   : sub-directory name (useful for versioning runs)

    Returns
    -------
    Path  the directory that was written
    """
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, str] = {}
    for key, model in models.items():
        dest = save_model(model, run_dir / key)
        manifest[key] = dest.name  # store filename only, not full path
        print(f"  Saved  {key:25s}  →  {dest}")

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n  Manifest  →  {manifest_path}")
    return run_dir


def load_experiment(run_dir: str | Path) -> dict:
    """Load all models saved by :func:`save_experiment`.

    Parameters
    ----------
    run_dir : directory written by :func:`save_experiment`

    Returns
    -------
    dict  {key: model}  identical structure to ``build_experiment`` output
    """
    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest found in {run_dir}")

    manifest: dict[str, str] = json.loads(manifest_path.read_text())
    models: dict = {}
    for key, filename in manifest.items():
        model = load_model(run_dir / filename)
        models[key] = model
        print(f"  Loaded  {key:25s}  ←  {filename}")

    return models


# ---------------------------------------------------------------------------
# Aggregation-store save / load  (used for feature re-building at inference)
# ---------------------------------------------------------------------------


def save_agg_store(store: dict, path: str | Path) -> Path:
    """Pickle the aggregation store produced by ``build_historical_agg_features``.

    Parameters
    ----------
    store : dict returned by ``build_historical_agg_features``
    path  : destination file (.pkl extension is enforced)

    Returns
    -------
    Path  the actual file written
    """
    path = Path(path).with_suffix(_EXT["store"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(store, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved  agg_store  →  {path}")
    return path


def load_agg_store(path: str | Path) -> dict:
    """Load the aggregation store saved by :func:`save_agg_store`.

    Parameters
    ----------
    path : .pkl file written by :func:`save_agg_store`

    Returns
    -------
    dict  the original aggregation store
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Agg store not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)
