import numpy as np
from sklearn.preprocessing import StandardScaler
import pandas as pd
import sqlite3
import json
import joblib
import ast
import re
import sys
import hashlib
import os
import secrets
from dataclasses import dataclass, field
from typing import Callable
from contextlib import closing
import hmac
import io
import difflib
import warnings
import time
from contextlib import contextmanager
from functools import partial
import sklearn
from scipy.stats import wasserstein_distance
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV, Ridge, SGDClassifier, SGDRegressor
from sklearn.metrics import average_precision_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import check_is_fitted
from sklearn.linear_model import ElasticNet


_SCHEMA_1 = """CREATE TABLE IF NOT EXISTS model_memory (
    memory_name TEXT PRIMARY KEY,
    model_sample BLOB,
    model_type TEXT,
    x_shape TEXT,
    y_shape TEXT,
    params TEXT NOT NULL,
    sklearn_version TEXT,
    data_fingerprint TEXT,
    model_blob BLOB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
_SCHEMA_VERSION = 2
# every column except the primary key and params; init_db adds whichever an older database lacks
# (SQLite cannot ADD a column with a CURRENT_TIMESTAMP default, so created_at is added without one)
_ADDED_COLUMNS = {"model_sample": "BLOB", "model_type": "TEXT", "x_shape": "TEXT", "y_shape": "TEXT",
                  "sklearn_version": "TEXT", "data_fingerprint": "TEXT", "model_blob": "BLOB",
                  "created_at": "TIMESTAMP"}
 
# ------------------------------------------------------------------ registry
@dataclass(frozen=True)
class ModelSpec:
    key: str                  # stored in model_type; never rename
    cls: type                 # the exact class this spec handles
    dump: Callable            # model -> (params dict, blob bytes or None)
    restore: Callable         # (params, blob) -> model, or None if it cannot be restored
    update: Callable          # (model, X_already_preprocessed, y, **kw) -> None
    needs_preproc: bool = True    # store imputer + scaler with the model?
    uses_blob: bool = False       # stored as a joblib blob instead of JSON?
    task: str = "classification"  # task used for registry.
    variant: Callable = None      # for composite models
    update_kind: str = None       # "refit": update() replaces the fit (old data is forgotten); "continue": it starts
                                  # from the saved state; "inherit": a composite, ask the inner model; None: custom
    partial_classes: bool = False # may update() get a batch that lacks some of the known classes?
 
@dataclass
class MetricAdvice:
    primary: str                                   # use as refit=
    scoring: list                                  # use as scoring=
    cv: int                                        # safe number of folds
    reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
 
    def grid_kwargs(self):
        """Ready to unpack: GridSearchCV(pipe, grid, **advice.grid_kwargs())"""
        return dict(scoring=self.scoring, refit=self.primary, cv=self.cv)
 
    def __str__(self):
        out = [f"primary : {self.primary}",
               f"scoring : {list(self.scoring)}",
               f"cv      : {self.cv}"]
        out += [f"  why  - {r}" for r in self.reasons]
        out += [f"  WARN - {w}" for w in self.warnings]
        return "\n".join(out)
        
def fix_serialized_string(raw_db_value):
    if not raw_db_value:
        return None
        
  
    if isinstance(raw_db_value, (tuple, list)):
        raw_db_value = raw_db_value[0]
        
    # If it's a string representation of the dataclass, parse out the values manually
    if isinstance(raw_db_value, str) and raw_db_value.startswith("NormalizationConfig"):
        # Use regex to extract the lists and strings from the text representation
        try:
            # Extract feature_cols
            feature_cols = ast.literal_eval(re.search(r"feature_cols=(\[.*?\])", raw_db_value).group(1))
            # Extract target_col_name
            target_col_name = re.search(r"target_col_name=['\"](.*?)['\"]", raw_db_value).group(1)
            # Extract mean numbers
            mean_str = re.search(r"mean=array\(\[(.*?)\]\)", raw_db_value).group(1)
            mean = [float(x) for x in mean_str.replace(',', ' ').split()]
            # Extract std numbers
            std_str = re.search(r"std=array\(\[(.*?)\]\)", raw_db_value).group(1)
            std = [float(x) for x in std_str.replace(',', ' ').split()]
            
            # Reconstruct the perfect dictionary the compiled class needs
            clean_dict = {
                "feature_cols": feature_cols,
                "target_col_name": target_col_name,
                "mean": mean,
                "std": std
            }
            # Return it as a clean JSON string
            return json.dumps(clean_dict)
        except Exception:
            return raw_db_value

    return raw_db_value

class PredictionHelper:
    @staticmethod
    def explain_predictions(model, X, names=None, top_k=None):
        """Label, display name, confidence (probability of the predicted label) and ranked classes per row.
        names: {label or str(label): display name}, or a list in classes_ order. top_k None = all classes."""
        classes = list(model.classes_)
        if names is None:
            names = {}
        elif not isinstance(names, dict):
            if len(names) != len(classes):
                raise ValueError(f"names has {len(names)} entries but the model has {len(classes)} classes")
            names = dict(zip(classes, names))
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1, or None for every class")

        def display(c):
            return next((names[k] for k in (c, str(c)) if k in names), str(c))

        position = {c: i for i, c in enumerate(classes)}
        rows = []
        for label, p in zip(model.predict(X), model.predict_proba(X)):
            order = np.argsort(p)[::-1][:top_k]
            rows.append({"label": label, "name": display(label), "confidence": float(p[position[label]]),
                         "ranking": [(display(classes[i]), round(float(p[i]), 3)) for i in order]})
        return rows



class LoadHistory:
    """One row per load_model call, kept in <database>.history.db so the memory database is not touched."""
    COLUMNS = ("loaded_at", "model_name", "model_key", "status", "chosen_memory",
               "closest_memory", "similarity", "detail")

    def __init__(self, db_path, keep=5000):
        self.path, self.keep = f"{db_path}.history.db", keep

    @staticmethod
    def model_name(like):
        if isinstance(like, str):
            return like
        if isinstance(like, Pipeline):
            like = like.steps[-1][1]
        return like.__name__ if isinstance(like, type) else type(like).__name__

    def record(self, **entry):
        entry.setdefault("loaded_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        try:
            with closing(sqlite3.connect(self.path, timeout=5)) as conn, conn:
                conn.execute(f"CREATE TABLE IF NOT EXISTS load_history ({', '.join(self.COLUMNS)})")
                conn.execute(f"INSERT INTO load_history VALUES ({', '.join('?' * len(self.COLUMNS))})",
                             [entry.get(c) for c in self.COLUMNS])
                conn.execute("DELETE FROM load_history WHERE rowid <= (SELECT MAX(rowid) FROM load_history) - ?",
                             (self.keep,))
        except Exception as e:      # history must never break a load
            print(f"[!] could not write load history: {type(e).__name__}: {e}")


class PipelineAssembly:
    """
    Saves fitted scikit-learn pipelines ("memories") in one SQLite file and loads them back by recognising the data.
 
    Typical use
    -----------
        pa = PipelineAssembly()
        pa.init_db("memories.db").close()            # relative paths go to Documents/PipelineAssembly/ by default (see db_dir)
        pa.register(Ridge, "ridge")                  # once per model class
        pipe = pa.new_pipeline(Ridge(alpha=3.0)).fit(X, y)
        pa.save_model(X, y, pipe)
        model, imputer, scaler = pa.load_model(X, y, like=Ridge)     # (None, None, None) if nothing matches
        pipe = pa.build_pipeline(model, imputer, scaler)
 
    Constructor parameters (all optional)
    -------------------------------------
    hyper_setup : list of str, or None (default)
        MLPClassifier only. Which MLP settings are saved. None saves every setting. A list saves only those names:
        for each non-default setting the list leaves out, save_model warns, and on load that setting is taken from
        `mlp_defaults` (or its built-in fallback), else scikit-learn's default (random_state comes back as 42).
        `hidden_layer_sizes` and `activation` are always saved, and `warm_start` is always restored as True.
        It must be a list: any other type raises TypeError, at save_model time (not at construction).
 
    mlp_defaults : dict, or None (default)
        MLPClassifier only, used when a memory is loaded: the value for any setting the memory did not store (an
        omitted `hyper_setup` entry, or a memory saved by an older version). A stored value always wins. None uses the
        built-in {max_iter: 1000, alpha: 1e-3, early_stopping: True, n_iter_no_change: 20}. A dict REPLACES those
        values instead of adding to them, and {} means "none" (scikit-learn's defaults). Names the installed
        scikit-learn does not know are ignored. With hyper_setup=None it has no effect on new memories.
 
    linear_hyper : list of str, or None (default)
        LinearRegression and Ridge only. Same rules as hyper_setup (None = save everything, a list = only those names
        and a warning for each non-default setting left out; omitted settings load as scikit-learn's defaults).
        Not used by LogisticRegression, which always saves every setting.
 
    sgd_avg_state : tuple of str, or None (default)
        SGDClassifier and SGDRegressor trained with average=True/int keep their running average in private
        scikit-learn attributes. These are the attribute names saved (and set again on load) so that update()
        continues the average. None means ("_standard_coef", "_standard_intercept", "_average_coef",
        "_average_intercept"). Change it only if a scikit-learn release renames them: a name the model does not have
        raises AttributeError at save_model. The block is only written when the model has `_average_coef`, so models
        without averaging are unaffected.
 
    sgd_hyper : list of str, or None (default)
        SGDClassifier and SGDRegressor only. Same rules as linear_hyper.
 
    sample_rows : int >= 10, or None; default 5000
        How many rows of training data each memory keeps for similarity matching (load_model(require_exact=False)): a
        deterministic subsample, the same rows of X and Y. It only shrinks the stored sample. Exact matching hashes
        ALL rows, so it is unaffected, and the saved x_shape still shows the full shape. None keeps every row. Below
        10, similarity matching can never succeed (the score is 0.0). Measured on same-distribution data at the default
        threshold of 0.9, a stored sample of 10 rows is recognised 97% of the time, 25 rows 98.8%, 100 rows 99.9% and
        200 rows 99.98%. Fewer rows also means a smaller file (3-column data: 21 KB with 900 rows, 2.8 KB with 100)
        and less of your data stored.
 
    blob_key : str, bytes, or None (default)
        Secret that signs pickled model blobs, which only RandomForestClassifier uses (every other model is stored
        as JSON and needs no key). The signature is checked before anything is unpickled, so a blob that was changed or
        moved fails with load_model status 'untrusted_blob'. A str is UTF-8 encoded. The key is looked up in this
        order: blob_key, the environment variable MODEL_MEMORY_KEY, the file "<database file>.key" (created
        with owner-only permissions the first time a blob is saved if neither of the other two exists; a load never
        creates it). The key is never stored in the database. Changing it makes older blobs fail verification.
 
    trust_blobs : bool, default False
        True loads pickled blobs WITHOUT checking a signature, including unsigned ones from older versions. A warning
        is issued at construction. Use it only for a database nobody else can write to.
 
    Attributes set by load_model
    ----------------------------
    last_status : 'loaded', 'no_memory', 'version_mismatch', 'no_exact_match', 'below_threshold', 'restore_failed',
                  'invalid_data' or 'untrusted_blob'
    last_error  : the reason for the last three, else None
    last_match  : dict (name, key, exact, similarity, fingerprint) after a successful load, else None
    """
    def __init__(self, hyper_setup=None, mlp_defaults=None, linear_hyper=None, sgd_avg_state=None,
                 sgd_hyper=None, sample_rows=5000, blob_key=None, trust_blobs=False, db_dir=None):
        # every parameter is documented in the class docstring
        self.hyper_setup = hyper_setup
        self.mlp_defaults = mlp_defaults
        self.linear_hyper = linear_hyper
        self._SGD_AVG_STATE = ("_standard_coef", "_standard_intercept", "_average_coef", "_average_intercept") if sgd_avg_state is None else sgd_avg_state
        self.sgd_hyper = sgd_hyper
        self.last_match = None
        self.last_status = None      # why the last load_model returned what it did
        self.last_error = None
        self.sample_rows = sample_rows
        self._blob_key = blob_key.encode("utf-8") if isinstance(blob_key, str) else blob_key
        self.trust_blobs = trust_blobs
        if trust_blobs:
            warnings.warn("trust_blobs=True: pickled model blobs are loaded without signature verification", stacklevel=2)
        self._REGISTRY = {}
        self.db_path = None
        self.db_dir = db_dir
        self._MLP_FALLBACK = dict(max_iter=1000, alpha=1e-3, early_stopping=True, n_iter_no_change=20)
 
        
    def _refit(self, model, X, y, **_): 
        model.fit(X, y) 
    
    def _builtin_defaults(self, cls):
        """The built-in (dump, restore, update, ...) for the model families this class knows, else None."""
        if issubclass(cls, LogisticRegressionCV):
            raise TypeError("LogisticRegressionCV cannot be stored (it has no single C). Fit a LogisticRegression "
                            "with the chosen C instead.")
        if issubclass(cls, MLPClassifier):
            return dict(dump=self._mlp_dump, restore=partial(self._mlp_restore, cls=cls), update=self._mlp_update,
                        task="classification", uses_blob=False, update_kind="continue")
        if issubclass(cls, LogisticRegression):
            return dict(dump=self._logreg_dump, restore=partial(self._logreg_restore, cls=cls), update=self._refit,
                        task="classification", uses_blob=False, update_kind="refit")
        if issubclass(cls, RandomForestClassifier):
            return dict(dump=self._blob_dump, restore=self._blob_restore, update=self._grow,
                        task="classification", uses_blob=True, update_kind="continue")
        if issubclass(cls, IsolationForest):
            return dict(dump=self._blob_dump, restore=self._blob_restore, update=self._iforest_update,
                        task="anomaly", uses_blob=True, update_kind="continue")
        if issubclass(cls, (LinearRegression, Ridge)):
            return dict(dump=self._linear_dump, restore=partial(self._linear_restore, cls=cls), update=self._refit,
                        task="regression", uses_blob=False, update_kind="refit")
        if cls is ElasticNet:             # exact class: Lasso subclasses ElasticNet and is not covered
            return dict(dump=self._elasticnet_dump, restore=self._elasticnet_restore, update=self._refit,
                        task="regression", uses_blob=False, update_kind="refit")
        if issubclass(cls, SGDClassifier):
            return dict(dump=self._sgd_dump, restore=partial(self._sgd_restore, cls=cls), update=self._sgd_update,
                        task="classification", uses_blob=False, update_kind="continue", partial_classes=True)
        if issubclass(cls, SGDRegressor):
            return dict(dump=self._sgd_dump, restore=partial(self._sgd_restore, cls=cls), update=self._sgd_update,
                        task="regression", uses_blob=False, update_kind="continue")
        if issubclass(cls, TransformedTargetRegressor):
            return dict(dump=self._ttr_dump, restore=self._ttr_restore, update=self._ttr_update,
                        task="regression", uses_blob=False, variant=self._ttr_variant, update_kind="inherit")
                        
        else:
            print('[>] Cant match any known Model.')
            return None
 
    def register(self, cls, key, dump=None, restore=None, update=None, needs_preproc=None,
                 uses_blob=None, task=None, variant=None, update_kind=None, partial_classes=None):
        """Register a model class. Anything left as None is taken from the built-in defaults for that family
        (uses_blob, task, variant, update_kind too); a model class we do not know needs dump=, restore= and update=.
        Functions you pass are always kept, only the missing ones are filled in.
        update_kind: "refit" | "continue" | "inherit" (see ModelSpec); leave None for a custom update rule."""
        if key in self._REGISTRY:
            raise ValueError(f"key {key!r} is already registered")
        if any(s.cls is cls for s in self._REGISTRY.values()):
            raise ValueError(f"{cls.__name__} is already registered")
 
        defaults = self._builtin_defaults(cls)
        funcs = dict(dump=dump, restore=restore, update=update)
        missing = [n for n, f in funcs.items() if f is None]
        if missing:
            if defaults is None:
                raise TypeError(f"[>] Unknown model class {cls.__name__}: pass dump=, restore= and update= "
                                f"(missing: {missing})")
            if len(missing) < 3:
                warnings.warn(f"register({key!r}): {missing} taken from the built-in defaults for {cls.__name__}; "
                              f"your own {[n for n in funcs if n not in missing]} kept", stacklevel=2)
            for n in missing:
                funcs[n] = defaults[n]
        if defaults is not None:
            if uses_blob is None:
                uses_blob = defaults["uses_blob"]
            if task is None:
                task = defaults["task"]
            if variant is None and len(missing) == 3:        # the variant belongs to the built-in dump/restore
                variant = defaults.get("variant")
            if "update" in missing:                          # the kind describes the built-in update rule
                if update_kind is None:
                    update_kind = defaults["update_kind"]
                if partial_classes is None:
                    partial_classes = defaults.get("partial_classes", False)
        self._REGISTRY[key] = ModelSpec(key, cls, funcs["dump"], funcs["restore"], funcs["update"],
                                        True if needs_preproc is None else needs_preproc,
                                        bool(uses_blob), task or "classification", variant,
                                        update_kind, bool(partial_classes))
 
    # ---- categorical columns: a ColumnTransformer = numeric branch + OneHotEncoder branch ----
    # The ONLY shape that can be stored (branches are found by CLASS; their names are kept
    def _cats_to_json(self, arr):
        """categories_ array -> JSON-safe list (NaN, which JSON cannot hold, becomes None)."""
        return [None if (isinstance(v, float) and v != v) else v for v in np.asarray(arr, dtype=object).tolist()]
 
    def _ct_parts(self, ct):
        """Validate a FITTED ColumnTransformer; return [(role, name, fitted_transformer, columns), ...] in output order."""
        check_is_fitted(ct)
        if ct.remainder != "drop":
            raise ValueError("only ColumnTransformer(remainder='drop') can be stored: list every column you want to use")
        if ct.transformer_weights:
            raise ValueError("ColumnTransformer(transformer_weights=...) cannot be stored: the weights would be lost and the "
                             "restored pipeline would predict differently. Scale the columns before the pipeline instead.")
        parts, seen = [], set()
        for name, t, cols in ct.transformers_:
            if isinstance(t, str):
                if name == "remainder" and t == "drop":
                    continue
                raise ValueError(f"branch {name!r} is {t!r}, which cannot be stored (only a numeric pipeline and a OneHotEncoder)")
            if not (isinstance(cols, (list, tuple, np.ndarray, pd.Index)) and all(isinstance(c, str) for c in cols)):
                raise ValueError(f"branch {name!r}: columns must be selected by name (a list of strings), "
                                 "not by position or with a selector")
            cols = list(cols)
            if isinstance(t, Pipeline):
                if [type(s) for _, s in t.steps] != [SimpleImputer, StandardScaler]:
                    raise ValueError(f"branch {name!r}: the numeric branch must be exactly "
                                     "Pipeline([SimpleImputer(strategy='median'), StandardScaler()])")
                imp, sc = t.steps[0][1], t.steps[1][1]
                if imp.strategy != "median" or imp.add_indicator:
                    raise ValueError(f"branch {name!r}: only SimpleImputer(strategy='median') without add_indicator")
                if not (sc.with_mean and sc.with_std):
                    raise ValueError(f"branch {name!r}: only a default StandardScaler")
                role = "num"
            elif isinstance(t, OneHotEncoder):
                if not (isinstance(t.categories, str) and t.categories == "auto"):
                    raise ValueError(f"branch {name!r}: OneHotEncoder(categories=...) is not supported, use the default 'auto'")
                if not (t.drop is None or (isinstance(t.drop, str) and t.drop in ("first", "if_binary"))):
                    raise ValueError(f"branch {name!r}: OneHotEncoder drop must be None, 'first' or 'if_binary'")
                if t.min_frequency is not None or t.max_categories is not None:
                    raise ValueError(f"branch {name!r}: grouping infrequent categories is not supported")
                if t.handle_unknown not in ("error", "ignore") or t.feature_name_combiner != "concat":
                    raise ValueError(f"branch {name!r}: handle_unknown must be 'error' or 'ignore'")
                role = "cat"
            else:
                raise ValueError(f"branch {name!r}: {type(t).__name__} cannot be stored. Supported: "
                                 "Pipeline([SimpleImputer(median), StandardScaler]) for numbers and OneHotEncoder for text")
            if role in seen:
                raise ValueError(f"only one {role!r} branch can be stored")
            seen.add(role)
            parts.append((role, name, t, cols))
        if not parts:
            raise ValueError("the ColumnTransformer has no branches")
        return parts
 
    def _ct_to_params(self, ct):
        out = []
        for role, name, t, cols in self._ct_parts(ct):
            if role == "num":
                imp, sc = t.steps[0][1], t.steps[1][1]
                out.append({"role": "num", "name": name, "columns": cols,
                            "step_names": [t.steps[0][0], t.steps[1][0]],
                            "imputer": {"statistics": imp.statistics_.tolist()},
                            "scaler": {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                                       "var": sc.var_.tolist(), "n_samples": np.asarray(sc.n_samples_seen_).tolist()}})
            else:
                out.append({"role": "cat", "name": name, "columns": cols,
                            "categories": [self._cats_to_json(c) for c in t.categories_],
                            "handle_unknown": t.handle_unknown, "drop": t.drop,
                            "sparse_output": bool(t.sparse_output), "dtype": np.dtype(t.dtype).name})
        return {"preproc_kind": "column_transformer",
                "column_transformer": {"input_columns": list(ct.feature_names_in_),
                                       "sparse_threshold": float(ct.sparse_threshold), "parts": out}}
 
    def _ct_from_dict(self, c):
        """Rebuild a fitted ColumnTransformer. A dummy fit on a frame that contains every saved category builds
        sklearn's own bookkeeping (output columns, indices, drop_idx_...); then the numeric statistics are set."""
        rng = np.random.RandomState(0)
        parts = c["parts"]
        longest = max([len(col) for p_ in parts if p_["role"] == "cat" for col in p_["categories"]] + [2])
        n_rows = longest + 2
        data = {col: rng.randn(n_rows) for col in c["input_columns"]}
        transformers = []
        for p_ in parts:
            if p_["role"] == "num":
                pipe = Pipeline([(p_["step_names"][0], SimpleImputer(strategy="median")),
                                 (p_["step_names"][1], StandardScaler())])
                transformers.append((p_["name"], pipe, p_["columns"]))
            else:
                ohe = OneHotEncoder(handle_unknown=p_["handle_unknown"], drop=p_["drop"],
                                    sparse_output=p_["sparse_output"], dtype=np.dtype(p_["dtype"]).type)
                transformers.append((p_["name"], ohe, p_["columns"]))
                for col, cats in zip(p_["columns"], p_["categories"]):
                    vals = [np.nan if v is None else v for v in cats]
                    data[col] = pd.Series([vals[i % len(vals)] for i in range(n_rows)])
        ct = ColumnTransformer(transformers, remainder="drop", sparse_threshold=c["sparse_threshold"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ct.fit(pd.DataFrame(data, columns=c["input_columns"]))
        for p_ in parts:
            fitted = ct.named_transformers_[p_["name"]]
            if p_["role"] == "num":
                imp, sc = fitted.steps[0][1], fitted.steps[1][1]
                imp.statistics_ = np.array(p_["imputer"]["statistics"], dtype=float)
                sc.mean_ = np.array(p_["scaler"]["mean"], dtype=float)
                sc.scale_ = np.array(p_["scaler"]["scale"], dtype=float)
                sc.var_ = np.array(p_["scaler"]["var"], dtype=float)
                sc.n_samples_seen_ = p_["scaler"]["n_samples"]
            elif [self._cats_to_json(x) for x in fitted.categories_] != p_["categories"]:
                raise ValueError("the restored one-hot encoder does not reproduce the stored categories")
        return ct
     
    def _unwrap(self, obj):
        """GridSearchCV/RandomizedSearchCV -> best pipeline -> its final model."""
        if hasattr(obj, "best_estimator_"):
            obj = obj.best_estimator_
        if isinstance(obj, Pipeline):
            obj = obj.steps[-1][1]
        return obj
        
        
    def _storage_key(self, obj, spec):
        if spec.variant is None:
            return spec.key
            
        obj = self._unwrap(obj)
        if isinstance(obj, (str, type)):
            raise TypeError(f"{spec.key} memories depend on what the model WRAPS, so like= must be an "
                            f"INSTANCE, for example like=TransformedTargetRegressor(regressor=Ridge(), "
                            f"transformer=StandardScaler()). Got {obj!r}.")
        return f"{spec.key}:{spec.variant(obj)}"
        
    def _ttr_target_kind(self, m):
        t = m.transformer_ if hasattr(m, "transformer_") else m.transformer
        if isinstance(t, StandardScaler):
            if not (t.with_mean and t.with_std):
                raise ValueError("only a default StandardScaler can be stored as the target transformer")
            return "standard"
        func, inverse = (m.func, m.inverse_func) if t is None else (getattr(t, "func", None), getattr(t, "inverse_func", None))
        if func is np.log1p and inverse is np.expm1:
            return "log1p"
        raise ValueError(f"target transformer {type(t).__name__ if t is not None else 'func=' } is not supported. "
                         "Supported: StandardScaler, or func=np.log1p with inverse_func=np.expm1")
 
    def _ttr_variant(self, m):
        inner = m.regressor_ if hasattr(m, "regressor_") else m.regressor
        if inner is None:                              # sklearn's own default for regressor=None
            inner = LinearRegression()
        if isinstance(inner, Pipeline):
            raise ValueError("a TransformedTargetRegressor that wraps a Pipeline cannot be stored: the imputer and "
                             "scaler would be hidden inside it. Put the wrapper INSIDE the pipeline instead: "
                             "Pipeline([imputer, scaler, ('model', TransformedTargetRegressor(regressor=..., transformer=...))])")
        return f"{self.spec_for(inner).key}/{self._ttr_target_kind(m)}"
 
    def _ttr_dump(self, m):
        inner = m.regressor_
        if isinstance(inner, TransformedTargetRegressor):
            raise ValueError("nested TransformedTargetRegressor is not supported")
        self._ttr_variant(m)                           # runs every validation (Pipeline inside, bad transformer, unknown model)
        inner_spec = self.spec_for(inner)
        if inner_spec.task != "regression" or inner_spec.uses_blob or not inner_spec.needs_preproc:
            raise ValueError(f"the wrapped model {inner_spec.key!r} cannot be stored through the wrapper "
                             "(it must be a regression model stored as JSON that uses the imputer and scaler)")
        if getattr(m, "_training_dim", 1) != 1:
            raise ValueError("only a single 1-D target is supported")
        kind = self._ttr_target_kind(m)
        target = {"kind": kind}
        if kind == "standard":
            t = m.transformer_
            target.update(mean=np.asarray(t.mean_).tolist(), scale=np.asarray(t.scale_).tolist(),
                          var=np.asarray(t.var_).tolist(), n_samples=np.asarray(t.n_samples_seen_).tolist())
        inner_params, _ = inner_spec.dump(inner)
        return {"kind": "TransformedTargetRegressor", "inner_key": inner_spec.key, "inner": inner_params,
                "target": target, "n_features": int(inner.n_features_in_)}, None
 
    def _ttr_restore(self, p, blob):
        inner = self._REGISTRY[p["inner_key"]].restore(p["inner"], None)     # restored by ITS OWN registration
        if inner is None:
            return None
        kind = p["target"]["kind"]
        template = (StandardScaler() if kind == "standard"
                    else FunctionTransformer(func=np.log1p, inverse_func=np.expm1, check_inverse=False))
        ttr = TransformedTargetRegressor(regressor=LinearRegression(), transformer=template)
        rng = np.random.RandomState(0)
        n = p["n_features"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ttr.fit(rng.randn(n + 2, n), rng.rand(n + 2) + 1.0)     # dummy fit; positive targets are valid for log1p too
        ttr.set_params(regressor=clone(inner))     # an UNFITTED template of the right class and settings: GridSearchCV clones it
        ttr.regressor_ = inner                     # the real fitted model replaces the dummy's
        if kind == "standard":
            t = ttr.transformer_
            t.mean_ = np.array(p["target"]["mean"], dtype=float)
            t.scale_ = np.array(p["target"]["scale"], dtype=float)
            t.var_ = np.array(p["target"]["var"], dtype=float)
            t.n_samples_seen_ = p["target"]["n_samples"]
        return ttr
 
    def _ttr_update(self, model, X, y, **kw):
        """Transform the new targets with the STORED target transformer (frozen, like the feature scaler),
        then apply the wrapped model's own update rule."""
        y_t = model.transformer_.transform(np.asarray(y, dtype=float).reshape(-1, 1)).ravel()
        self.spec_for(model.regressor_).update(model.regressor_, X, y_t, **kw)
        
        
    def spec_for(self, obj):
        """Find the ModelSpec from a model, class, Pipeline, search object or key string."""
        obj = self._unwrap(obj)
        if isinstance(obj, str):
            if obj in self._REGISTRY:
                return self._REGISTRY[obj]
            hint = difflib.get_close_matches(obj, list(self._REGISTRY), n=1)
            raise KeyError(f"[>] Unknown model {obj!r}."
                           + (f" Did you mean {hint[0]!r}?" if hint else "")
                           + f" Registered: {sorted(self._REGISTRY)}")
        cls = obj if isinstance(obj, type) else type(obj)
        for s in self._REGISTRY.values():
            if s.cls is cls:                       # exact class only, no guessing by inheritance
                return s
        raise TypeError(f"{cls.__name__} is not registered. Registered: "
                        f"{[s.cls.__name__ for s in self._REGISTRY.values()]}. "
                        "Add it with register(...).")
     
     
    # ------------------------------------------------------- per-model: dump/restore
    # ---- hyper-parameters <-> JSON. numpy scalars/arrays, tuples and dicts (class_weight) are converted instead of
    # silently dropped; a dict travels as {"__dict__": [[key, value], ...]} because JSON would turn int keys into text.
    def _enc_param(self, v):
        """-> (ok, json_value)"""
        if isinstance(v, np.generic):
            v = v.item()
        if v is None or isinstance(v, (str, bool, int, float)):
            return True, v
        if isinstance(v, np.ndarray):
            v = v.tolist()
        if isinstance(v, (list, tuple)):
            out = []
            for item in v:
                ok, e = self._enc_param(item)
                if not ok:
                    return False, None
                out.append(e)
            return True, out
        if isinstance(v, dict):
            pairs = []
            for k, val in v.items():
                ok_k, ek = self._enc_param(k)
                ok_v, ev = self._enc_param(val)
                if not (ok_k and ok_v) or isinstance(ek, list):
                    return False, None
                pairs.append([ek, ev])
            return True, {"__dict__": pairs}
        return False, None
 
    def _differs(self, a, b):
        try:
            return bool(np.any(a != b))
        except Exception:
            return True
 
    def _json_safe(self, params, keys=None, skip=(), defaults=None):
        """params -> JSON-safe dict. keys=None stores everything storable; a list stores only those names, but
        warns when that list leaves out a setting that differs from the class default (it would silently change
        on restore). Anything that cannot be stored (e.g. a RandomState instance) also warns."""
        out = {}
        for k, v in params.items():
            if k in skip:
                continue
            if keys is not None and k not in keys:
                if defaults is not None and k in defaults and self._differs(v, defaults[k]):
                    warnings.warn(f"hyper-parameter {k}={v!r} is not in your hyper list, so it is NOT stored and "
                                  f"the restored model will use its default ({defaults[k]!r}). Add {k!r} to the list "
                                  "(or pass None to store everything).", stacklevel=3)
                continue
            ok, e = self._enc_param(v)
            if ok:
                out[k] = e
            else:
                warnings.warn(f"hyper-parameter {k}={v!r} cannot be stored; the restored model will use its default",
                              stacklevel=3)
        return out
 
    def _json_restore(self, hyper):
        out = {}
        for k, v in (hyper or {}).items():
            if isinstance(v, dict) and "__dict__" in v:
                v = {a: b for a, b in v["__dict__"]}
            out[k] = v
        return out
 
    def _default_params(self, m):
        try:
            return type(m)().get_params()
        except Exception:
            return None
 
    def _mlp_fallback(self):
        """What _mlp_restore fills in for a setting the memory did not store: mlp_defaults if given (it REPLACES the
        built-in values, it is not merged with them), else the built-in ones."""
        return dict(self._MLP_FALLBACK) if self.mlp_defaults is None else dict(self.mlp_defaults)
 
    def _mlp_dump(self, m):
        hyper_setup = self.hyper_setup            # None = store every setting
        if hyper_setup is not None and not isinstance(hyper_setup, list):
            raise TypeError(f'[>] hyper_setup must be a list type, not {type(hyper_setup)}')
        return {
            "coefs": [c.tolist() for c in m.coefs_],
            "intercepts": [b.tolist() for b in m.intercepts_],
            "classes": m.classes_.tolist(),
            "n_features": int(m.n_features_in_),
            "hidden_layer_sizes": np.atleast_1d(m.hidden_layer_sizes).astype(int).tolist(),
            "activation": m.activation,
            # progress counters: t_ drives the 'invscaling' learning-rate schedule of the sgd solver
            "t": float(m.t_), "n_iter": int(m.n_iter_), "loss": float(m.loss_),
            # warn against the value a restore will REALLY use for an omitted setting: mlp_defaults / the built-in
            # fallback where they name it, scikit-learn's default otherwise
            "hyper": self._json_safe(m.get_params(), hyper_setup, skip=("hidden_layer_sizes", "warm_start"),
                                     defaults={**(self._default_params(m) or {}), **self._mlp_fallback()}),
        }, None
 
    def _mlp_reset_stopping_state(self, m):
        """warm_start keeps the stopping bookkeeping of the PREVIOUS fit: the best validation score / best loss and
        the best weights it was reached with. A new fit is then judged against the old data's best, never beats it,
        and at the end scikit-learn puts the OLD best weights back (early_stopping) or stops after n_iter_no_change
        epochs (no early stopping), so the update is undone or cut short. This redoes what _initialize does."""
        if m.solver not in ("sgd", "adam"):
            return
        m.loss_curve_ = []
        m._no_improvement_count = 0
        if m.early_stopping:
            m.validation_scores_ = []
            m.best_validation_score_ = -np.inf
            m.best_loss_ = None
        else:
            m.validation_scores_ = None
            m.best_validation_score_ = None
            m.best_loss_ = np.inf
        m._best_coefs = [c.copy() for c in m.coefs_]
        m._best_intercepts = [b.copy() for b in m.intercepts_]
 
    def _mlp_update(self, model, X, y, **_):
        """Continue training from the current weights on (X, y). The stopping state of the earlier fit is cleared
        first, and warm_start is forced on (without it fit() would throw the weights away and start from random)."""
        self._mlp_reset_stopping_state(model)
        model.set_params(warm_start=True)
        model.fit(X, y)
 
    def _mlp_restore(self, p, blob, cls=MLPClassifier):
        mlp_defaults = self._mlp_fallback()
 
        model = cls(hidden_layer_sizes=tuple(p["hidden_layer_sizes"]),
                              activation=p["activation"], max_iter=1, random_state=42)
        classes = np.array(p["classes"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(np.zeros((len(classes), p["n_features"])), classes)   # builds internal state
     
        model.coefs_ = [np.array(c) for c in p["coefs"]]
        model.intercepts_ = [np.array(b) for b in p["intercepts"]]
     
        valid = cls().get_params()                       # a memory from another sklearn may hold unknown names
        # max_iter=1 above is only for the dummy fit: a setting nobody stored must come back as scikit-learn's default
        hyper = {"max_iter": valid["max_iter"], **mlp_defaults, **self._json_restore(p.get("hyper", {}))}
        hyper = {k: v for k, v in hyper.items() if k in valid and k not in ("warm_start", "hidden_layer_sizes")}
        model.set_params(**hyper, warm_start=True)
        # random_state falls back to 42 only when the saved one could not be stored (a RandomState instance;
        # _json_safe warned about that when the memory was saved)
 
        # the dummy fit's counters belong to throw-away data.
        if "t" in p:
            model.t_, model.n_iter_, model.loss_ = float(p["t"]), int(p["n_iter"]), float(p["loss"])
        # ...and its early-stopping bookkeeping was initialised for ITS settings, redo it for the real ones
        self._mlp_reset_stopping_state(model)
        return model
 
    def _sgd_dump(self, m):
        sgd_hyper = self.sgd_hyper                  # None = store every setting
        params = {
            "kind": type(m).__name__,
            "coef": np.asarray(m.coef_).tolist(),
            "intercept": np.asarray(m.intercept_).tolist(),
            "classes": m.classes_.tolist() if hasattr(m, "classes_") else None,
            "n_features": int(m.n_features_in_),
            "t": float(m.t_),
            "n_iter": int(np.max(m.n_iter_)),
            "hyper": self._json_safe(m.get_params(), sgd_hyper, defaults=self._default_params(m)),
        }
        if isinstance(getattr(m, "class_weight", None), dict):   # e.g. frozen from "balanced" by _sgd_update;
            params["class_weight_by_class"] = [float(m.class_weight[c]) for c in m.classes_]   # JSON would turn int keys into text
        if hasattr(m, "_average_coef"):
            params["average_state"] = {k: np.asarray(getattr(m, k)).tolist() for k in self._SGD_AVG_STATE}
        return params, None
        
    def _sgd_restore(self, p, blob, cls=SGDClassifier):
        valid = cls().get_params()
        hyper = {k: v for k, v in self._json_restore(p["hyper"]).items() if k in valid}
        classes = np.array(p["classes"]) if p.get("classes") is not None else None
        if p.get("class_weight_by_class") is not None:
            hyper["class_weight"] = dict(zip(classes.tolist(), p["class_weight_by_class"]))
        real_params = cls(**hyper).get_params()                # real settings, defaults filled in
        model = cls(**hyper)
 
        safe = dict(early_stopping=False, max_iter=1, tol=None, average=False, warm_start=False)
        if "class_weight" in valid:                  # only the classifier has it
            safe["class_weight"] = None
        model.set_params(**safe)
        rng = np.random.RandomState(0)
        if classes is not None:                      # classifier: every class must appear in the dummy data
            X_dummy, y_dummy = rng.randn(2 * len(classes), p["n_features"]), np.tile(classes, 2)
        else:                                        # regressor
            X_dummy, y_dummy = rng.randn(p["n_features"] + 2, p["n_features"]), rng.randn(p["n_features"] + 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # "did not converge" on throw-away data
            model.fit(X_dummy, y_dummy)
        model.set_params(**real_params)
 
        model.coef_ = np.array(p["coef"], dtype=float)
        model.intercept_ = np.array(p["intercept"], dtype=float)
        model.t_ = float(p["t"])
        model.n_iter_ = int(p["n_iter"])
        for name, value in (p.get("average_state") or {}).items():
            setattr(model, name, np.array(value, dtype=float))
        return model
        
    def _balanced_weights(self, classes, y):
        """class_weight='balanced' computed from THIS batch. A class the batch lacks gets weight 1.0 (it has no rows to
        weigh); compute_class_weight itself raises if a listed class is absent from y."""
        y = np.asarray(y).ravel()
        classes = classes.tolist()
        present = [c for c in classes if np.any(y == c)]
        weights = {c: 1.0 for c in classes}
        weights.update(zip(present, compute_class_weight("balanced", classes=np.array(present), y=y).tolist()))
        return weights
 
    def _check_update_classes(self, model, y, partial):
        """A classifier's label set is fixed when it is fitted. Refuse a batch that would silently break it."""
        classes = getattr(model, "classes_", None)
        if classes is None:
            return
        seen = set(np.unique(np.asarray(y)).tolist())
        known = set(np.asarray(classes).tolist())
        if seen - known:
            raise ValueError(f"the new data has labels the model has never seen: {sorted(seen - known)} "
                             f"(it knows {sorted(known)}). Refit from scratch with new_pipeline() instead.")
        if (known - seen) and not partial:
            raise ValueError(f"the new data has no samples of {sorted(known - seen)}, which {type(model).__name__} "
                             "knows. Updating on a batch that lacks a class would break it; include every class "
                             "(replay=(X_old, y_old) adds the old rows).")
 
    def _concat_replay(self, replay, X, y):
        Xr, yr = replay
        if hasattr(X, "iloc"):
            if not hasattr(Xr, "iloc") or list(Xr.columns) != list(X.columns):
                raise ValueError("replay X must be a DataFrame with the same columns as the new X")
            Xa = pd.concat([Xr, X], ignore_index=True)
        else:
            Xa = np.vstack([np.asarray(Xr), np.asarray(X)])
        return Xa, np.concatenate([np.asarray(yr), np.asarray(y)])
 
    def _sgd_update(self, model, X, y, epochs=1, **kw):
        """TRUE incremental learning: partial_fit makes `epochs` pass(es) over (X, y) starting from
        the loaded weights and keeps the learning-rate schedule going (t_). New data may only
        contain classes the model already knows (it may lack some of them)."""
        is_clf = hasattr(model, "classes_")
        if is_clf:
            self._check_update_classes(model, y, partial=True)
        if getattr(model, "class_weight", None) == "balanced":      # partial_fit does not accept the string
            model.set_params(class_weight=self._balanced_weights(model.classes_, y))
        for _ in range(epochs):
            if is_clf:
                model.partial_fit(X, y, classes=model.classes_)
            else:
                model.partial_fit(X, y)
 
    def _logreg_dump(self, m, logreg_hyper=None):
        return {
            "kind": "logreg",
            "coef": m.coef_.tolist(),
            "intercept": m.intercept_.tolist(),
            "classes": m.classes_.tolist(),
            "n_features": int(m.n_features_in_),
            "hyper": self._json_safe(m.get_params(), logreg_hyper, defaults=self._default_params(m)),
        }, None
 
 
    def _logreg_restore(self, p, blob, cls=LogisticRegression):
        return self.logreg_from_dict(p, cls=cls)
 
    def _blob_dump(self, m):
        blob = self._joblib_dumps(m)
        params = {
            "classes": m.classes_.tolist() if hasattr(m, "classes_") else None,
            "n_features": int(m.n_features_in_),
            "feature_names": list(m.feature_names_in_) if hasattr(m, "feature_names_in_") else None,
            "n_estimators": len(getattr(m, "estimators_", [])),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "size_bytes": len(blob),
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        }
        print(f"[>] serialized {type(m).__name__}: {params['n_estimators']} trees, "
              f"{len(blob) / 1e6:.2f} MB compressed")
        return params, blob
        
    
     
     
    def _blob_restore(self, p, blob):
        if blob is None:
            print("[!] this memory has no stored model blob")
            return None
        blob = bytes(blob)
        if hashlib.sha256(blob).hexdigest() != p.get("sha256"):
            print("[!] integrity check failed (blob damaged or changed); not loading it")
            return None
        try:
            model = joblib.load(io.BytesIO(blob))
        except Exception as e:            # other python/numpy/sklearn, corrupt file, ...
            print(f"[!] model blob could not be unpickled: {e}")
            return None
        if getattr(model, "n_features_in_", None) != p["n_features"]:
            print("[!] stored model expects a different number of features; not loading it")
            return None
        return model
     
     
    
    
    def _user_folder(self, kind):
        """The user's Documents folder, or the per-user application data folder."""
        home = os.path.expanduser("~")
        if kind == "data":
            if sys.platform == "win32":
                return os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
            if sys.platform == "darwin":
                return os.path.join(home, "Library", "Application Support")
            return os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")
        if kind != "documents":
            raise ValueError("db_dir must be 'documents', 'data' or a folder path")
        if sys.platform == "win32":             # Documents may be moved (e.g. into OneDrive): ask Windows
            try:
                import winreg
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                    r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as k:
                    return os.path.expandvars(winreg.QueryValueEx(k, "Personal")[0])
            except OSError:
                pass
        elif sys.platform != "darwin":          # Linux: the folder name can be localised
            config = os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
            try:
                with open(os.path.join(config, "user-dirs.dirs"), encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("XDG_DOCUMENTS_DIR="):
                            return line.split("=", 1)[1].strip().strip('"').replace("$HOME", home)
            except OSError:
                pass
        return os.path.join(home, "Documents")

    def get_database_path(self, db_path):
        """Absolute paths are kept. A relative name goes into db_dir= (or env MODEL_MEMORY_DIR):
        'documents' (default) or 'data' give a PipelineAssembly folder there; anything else is a folder path."""
        db_path = os.path.expanduser(os.fspath(db_path))
        if os.path.isabs(db_path):
            return db_path
        where = os.fspath(self.db_dir or os.environ.get("MODEL_MEMORY_DIR") or "documents")
        if where in ("documents", "data"):
            folder = os.path.join(self._user_folder(where), "PipelineAssembly")
        else:
            folder = os.path.abspath(os.path.expanduser(where))
        return os.path.join(folder, db_path)

    def init_db(self, db_path):
        """Open (and create/upgrade) the database. Returns an OPEN connection: the caller closes it. The class's own
        save/load/list close theirs."""
        os.makedirs(os.path.dirname(self.get_database_path(db_path)), exist_ok=True)
        conn = sqlite3.connect(self.get_database_path(db_path), timeout=10)
        try:
            conn.execute(_SCHEMA_1)          # table always exists
            have = {r[1] for r in conn.execute("PRAGMA table_info(model_memory)")}
            if "params" not in have:             # cannot be added later (NOT NULL), so say so now, not at the first SELECT
                raise RuntimeError(
                    f"the 'model_memory' table in {self.get_database_path(db_path)!r} has no 'params' column (it has: "
                    f"{sorted(have)}). That file was made by a different or older layout, and CREATE TABLE IF NOT EXISTS "
                    "leaves an existing table alone. Point init_db at a new file, or move/delete this one.")
            for col, ddl in _ADDED_COLUMNS.items():          # a database made by an older version
                if col not in have:
                    conn.execute(f"ALTER TABLE model_memory ADD COLUMN {col} {ddl}")
                    print(f"[>] upgraded the memory database: added column {col!r}")
            if conn.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            conn.commit()
        except Exception:
            conn.close()
            raise
        self.db_path = db_path
        return conn
 
    def _joblib_dumps(self, obj, compress=3):
        try:
            buf = io.BytesIO()
            joblib.dump(obj, buf, compress=compress)      # joblib writes to any file object
            return buf.getvalue()
        except Exception as e:
            raise ValueError(f'[>] Failed to dump: {e}')
        
    
        
    def _shape_str(self, a):
        return str(tuple(int(s) for s in a.shape))
        
    def _factorize(self, values):
        """Text/category -> ordinal codes (sorted, so identical data gives identical codes; NaN -> -1)."""
        try:
            return pd.factorize(values, sort=True)[0].astype(np.float64)
        except TypeError as e:
            raise ValueError(f"[!] a column mixes types that cannot be ordered ({e}); cast it to str first")
 
    def _to_array(self, a):
        """Anything array-like -> a numeric ndarray. Text columns / string labels become ordinal codes, ONLY so
        CKA and the saved sample can compare data; the model itself never sees these codes."""
        if hasattr(a, "detach"):                       # torch tensor
            a = a.detach().cpu().numpy()
        if hasattr(a, "select_dtypes"):                # DataFrame
            a = a.copy()
            for c in list(a.select_dtypes(exclude="number").columns):
                a[c] = self._factorize(a[c])
            a = a.to_numpy(dtype=np.float64, na_value=np.nan)
        elif isinstance(a, pd.Series):
            a = (a.to_numpy(dtype=np.float64, na_value=np.nan) if pd.api.types.is_numeric_dtype(a)
                 else self._factorize(a))
        a = np.asarray(a)
        if a.dtype.kind in "OUS":
            if a.dtype.kind == "O":
                try:
                    return a.astype(np.float64)        # an object array that really holds numbers
                except (TypeError, ValueError):
                    pass
            if a.ndim == 1:
                a = self._factorize(a)
            elif a.ndim == 2:
                a = np.column_stack([self._factorize(a[:, j]) for j in range(a.shape[1])])
            else:
                raise ValueError("[!] text arrays with more than 2 dimensions are not supported")
        return a
 
    def _check_preproc(self, imputer, scaler):
        """The only imputer/scaler this memory can rebuild. Applies to a pipeline AND to explicit imputer=/scaler=."""
        if imputer is not None:
            if not isinstance(imputer, SimpleImputer):
                raise TypeError(f"imputer must be a SimpleImputer, not {type(imputer).__name__}")
            if imputer.strategy != "median" or imputer.add_indicator:
                raise ValueError("only SimpleImputer(strategy='median') without add_indicator can be stored")
            if not pd.isna(imputer.missing_values):
                raise ValueError("only SimpleImputer(missing_values=np.nan) can be stored")
        if scaler is not None:
            if not isinstance(scaler, StandardScaler):
                raise TypeError(f"scaler must be a StandardScaler, not {type(scaler).__name__}")
            if not (scaler.with_mean and scaler.with_std):
                raise ValueError("only a default StandardScaler can be stored")
    
    def _preproc_to_dict(self, imputer, scaler):
        return {
            "imputer_statistics": imputer.statistics_.tolist(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "scaler_var": scaler.var_.tolist(),
            "scaler_n_samples": np.asarray(scaler.n_samples_seen_).tolist(),   # an int, or one per column
            "feature_names": list(imputer.feature_names_in_)
                             if hasattr(imputer, "feature_names_in_") else None,
        }
    
    
    def _preproc_from_dict(self, p):
        n = len(p["imputer_statistics"])
        dummy = np.vstack([np.zeros(n), np.ones(n)])
 
        # dummy fit builds the internal state, then we overwrite with the real values
        dummy_df = pd.DataFrame(dummy, columns=p["feature_names"]) if p["feature_names"] else dummy
        imputer = SimpleImputer(strategy="median").fit(dummy_df)
        imputer.statistics_ = np.array(p["imputer_statistics"])
 
        scaler = StandardScaler().fit(dummy)
        scaler.mean_ = np.array(p["scaler_mean"])
        scaler.scale_ = np.array(p["scaler_scale"])
        scaler.var_ = np.array(p["scaler_var"])
        n_seen = p["scaler_n_samples"]
        scaler.n_samples_seen_ = np.array(n_seen) if isinstance(n_seen, list) else int(n_seen)
        return imputer, scaler
 
    def logreg_from_dict(self, p, warm_start=True, cls=LogisticRegression):
        valid = cls().get_params()                      # a memory from another sklearn may hold unknown names
        hyper = {k: v for k, v in self._json_restore(p["hyper"]).items() if k in valid}
        model = cls(**hyper)
     
        # Dummy fit so sklearn creates its own bookkeeping (classes_, n_features_in_, ...),
        # then overwrite the learned values. No early-stopping trap here, unlike the MLP.
        classes = np.array(p["classes"])
        X_dummy = np.zeros((2 * len(classes), p["n_features"]))
        y_dummy = np.tile(classes, 2)
        model.fit(X_dummy, y_dummy)
     
        model.coef_ = np.array(p["coef"], dtype=float)
        model.intercept_ = np.array(p["intercept"], dtype=float)
        model.classes_ = classes
     
        # warm_start=True: a later fit() starts from these weights instead of from zero
        model.set_params(warm_start=warm_start)
        return model
    
    
    def linear_cka(self, X, Y, eps=1e-12):
        """Linear CKA between two representations of the SAME rows (row i of X and of Y are the same example,
        e.g. two layers' activations). It is NOT a measure of how alike two different datasets are: use
        data_similarity for that."""
        
        X = self._to_array(X).astype(np.float64)
        Y = self._to_array(Y).astype(np.float64)
        if X.ndim == 0 or Y.ndim == 0:
            raise ValueError("inputs must have at least 1 dimension")
        X = X.reshape(X.shape[0], -1)
        Y = Y.reshape(Y.shape[0], -1)
    
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and Y must have the same number of samples.")
        n = X.shape[0]
        if n < 2:
            raise ValueError("CKA requires at least 2 samples.")
        if not (np.isfinite(X).all() and np.isfinite(Y).all()):
            # no array dumps here: the message below names the problem
 
            raise ValueError(f"X and Y must not contain NaN or inf (found {int(np.isnan(X).sum() + np.isnan(Y).sum())} NaN and {int(np.isinf(X).sum() + np.isinf(Y).sum())} inf).")
    
        X -= X.mean(axis=0, keepdims=True)
        Y -= Y.mean(axis=0, keepdims=True)
    
        # normalise first so the zero-variance check is scale-independent
        nx, ny = np.linalg.norm(X), np.linalg.norm(Y)
        if nx < eps or ny < eps:
            return 0.0
        X /= nx
        Y /= ny
    
        if max(X.shape[1], Y.shape[1]) > n:            # Gram form: n x n
            K, L = X @ X.T, Y @ Y.T
            hsic = np.sum(K * L)
            denom = np.linalg.norm(K, 'fro') * np.linalg.norm(L, 'fro')
        else:                                           # feature form: d x d
            hsic = np.linalg.norm(X.T @ Y, 'fro') ** 2
            denom = np.linalg.norm(X.T @ X, 'fro') * np.linalg.norm(Y.T @ Y, 'fro')
    
        if denom < eps:
            return 0.0
        return float(min(max(hsic / denom, 0.0), 1.0))


    def _impute_median(self, a):
        """Return a float copy with NaNs replaced by column medians (shape unchanged)."""
        a = self._to_array(a).astype(np.float64, order="C")   # copy
        if np.isnan(a).any():
            flat = a.reshape(a.shape[0], -1)             # view into `a`
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # "All-NaN slice": handled on the next line
                med = np.nanmedian(flat, axis=0)
            med = np.where(np.isnan(med), 0.0, med)      # all-NaN column fallback
            rows, cols = np.where(np.isnan(flat))
            flat[rows, cols] = med[cols]
        return a
    
    
    def save_model(self, conn=None, X=None, Y=None, model=None, imputer=None, scaler=None, name=None):
        if Y is None and X is not None and model is not None and not isinstance(model, str):
            if self.spec_for(model).task == "anomaly":
                Y = np.zeros(len(X))            # unsupervised: a constant placeholder target
        samples_none = X is None or Y is None
        models_none = model is None
        if samples_none:
            raise TypeError('[>] Some samples are None, cannot proceed to save models')
            
        if models_none:
            raise TypeError('[>] Imputer or scaler might be None, cannot proceed to save models')
			
        if self.db_path is None:
            raise TypeError('[>] Path to database is missing, consider call PipelineAssembly.init_db(db_path)')
        if isinstance(model, str):
            raise TypeError("save_model's signature changed: "
                            "save_model(X, Y, model_or_pipeline, imputer=None, scaler=None, name=None). "
                            "The type now comes from the model object, not from a string.")
 
        model, p_imp, p_sc = self._split_pipeline(model)
        imputer = imputer if imputer is not None else p_imp
        scaler = scaler if scaler is not None else p_sc
 
        spec = self.spec_for(model)
        check_is_fitted(model)
        key = self._storage_key(model, spec)
        fingerprint = self._fingerprint(X, Y)
 
        is_ct = isinstance(imputer, ColumnTransformer)
        if spec.needs_preproc and not is_ct and (imputer is None or scaler is None):
            raise ValueError(f"[>] {spec.key} memories store the imputer and scaler: pass a fitted "
                             "Pipeline (or imputer= and scaler=)")
        if is_ct and scaler is not None:
            raise ValueError("a ColumnTransformer replaces the imputer and scaler: pass only the ColumnTransformer")
        if not spec.needs_preproc and (imputer is not None or scaler is not None):
            raise ValueError(f"[>] {spec.key} memories do not store preprocessing, but this pipeline "
                             "has an imputer/scaler/ColumnTransformer. Predictions after loading would be wrong.")
        if not is_ct:
            self._check_preproc(imputer, scaler)         # also covers explicit imputer=/scaler= arguments
            for part in (imputer, scaler):
                if part is not None:
                    check_is_fitted(part)
 
        params, blob = spec.dump(model)
        if spec.needs_preproc:
            params.update(self._ct_to_params(imputer) if is_ct else self._preproc_to_dict(imputer, scaler))
 
        x_c, y_c = self._impute_median(self._to_array(X)), self._impute_median(self._to_array(Y))
        for label, arr in (("X", x_c), ("Y", y_c)):
            problem = self._finite_problem(label, arr)
            if problem:
                raise ValueError(f"cannot save a memory: {problem}")
        x_s, y_s = self._cap_rows(x_c, y_c)             # the sample kept for matching; the fingerprint covers all rows
        buf = io.BytesIO()
        np.savez_compressed(buf, x=x_s, y=y_s)
 
        digest = self._name_digest(fingerprint, X)
        params["name_digest"] = digest
        if conn is None:
            with closing(self.init_db(self.db_path)) as conn:
                # same data (and column names) -> same name -> the new row REPLACES the old one;
                # any other data -> a different name -> a new row for the similarity search to rank
                name = name or self._auto_name(conn, key, digest)
                if conn.execute("SELECT 1 FROM model_memory WHERE memory_name = ?", (name,)).fetchone():
                    warnings.warn(f"replacing existing memory {name!r}; the previous model will be lost", stacklevel=2)
                    
                if blob is not None:
                    params["blob_hmac"] = self._sign_blob(self._blob_secret(create=True), name, key, blob)
                with conn:
                    
                    conn.execute(
	                    "INSERT OR REPLACE INTO model_memory "
	                    "(memory_name, model_sample, model_type, x_shape, y_shape, params, "
	                    "sklearn_version, data_fingerprint, model_blob, created_at) "
	                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
	                    (name, sqlite3.Binary(buf.getvalue()), key, self._shape_str(x_c), self._shape_str(y_c),
	                     json.dumps(params), sklearn.__version__, fingerprint,
	                     sqlite3.Binary(blob) if blob is not None else None),
	                )
        else:
            name = name or self._auto_name(conn, key, digest)
            if blob is not None:
                params["blob_hmac"] = self._sign_blob(self._blob_secret(create=True), name, key, blob)
            with conn:
 
                conn.execute(
                    "INSERT OR REPLACE INTO model_memory "
                    "(memory_name, model_sample, model_type, x_shape, y_shape, params, "
                    "sklearn_version, data_fingerprint, model_blob, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                    (name, sqlite3.Binary(buf.getvalue()), key, self._shape_str(x_c), self._shape_str(y_c),
                     json.dumps(params), sklearn.__version__, fingerprint,
                     sqlite3.Binary(blob) if blob is not None else None),
                )
			
        print(f"[>] saved memory {name!r}")
        return name
 
    def _fingerprint(self, X, Y):
        """Full-length sha256 of the RAW data: every value, the shapes, and WHERE the NaN are.
        Numbers are hashed by value (int or float makes no difference); text by its actual strings, so
        renaming a level changes it (the ordinal codes CKA works on would not notice a rename that keeps
        the alphabetical order). Column NAMES are not part of it; a ColumnTransformer memory checks those
        separately. This is the exact-identity test; CKA only says how SIMILAR two datasets are."""
        h = hashlib.sha256(b"fingerprint-v1")
        for data in (X, Y):
            if hasattr(data, "select_dtypes"):                       # a DataFrame, column by column
                columns = [data[c] for c in data.columns]
            else:
                if isinstance(data, pd.Series):
                    columns = [data]
                else:
                    arr = data.detach().cpu().numpy() if hasattr(data, "detach") else np.asarray(data)
                    columns = [arr] if arr.ndim <= 1 else [arr[:, j] for j in range(arr.shape[1])]
            h.update(f"|{len(columns)} columns|".encode())
            for col in columns:
                col = pd.Series(col)
                if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
                    a = col.to_numpy(dtype=np.float64, na_value=np.nan)
                    nan = np.isnan(a)
                    h.update(b"n"); h.update(nan.tobytes())
                    h.update(np.ascontiguousarray(np.where(nan, 0.0, a) + 0.0).tobytes())     # + 0.0: -0.0 becomes 0.0
                else:                                                # text, category, bool: the actual strings
                    h.update(b"t")
                    for v in col.tolist():                           # every value length-prefixed: no separator
                        if pd.isna(v):                               # to forge, and NaN can never equal a string
                            h.update(b"N")
                        else:
                            s = str(v).encode("utf-8", "surrogatepass")
                            h.update(b"S" + len(s).to_bytes(8, "little") + s)
                h.update(f"|{len(col)}|".encode())
        return h.hexdigest()
        
    # ---- data validation / sample cap
    def _finite_problem(self, label, arr):
        arr = np.asarray(arr, dtype=np.float64)
        if np.isfinite(arr).all():
            return None
        return (f"{label} has {int(np.isinf(arr).sum())} inf and {int(np.isnan(arr).sum())} NaN values left after "
                "median imputation (NaN is imputed, inf never is: clean or drop those values)")
 
    def _cap_rows(self, x, y):
        """A memory keeps a bounded, deterministic sample (the SAME rows of x and y), not the whole dataset."""
        cap = self.sample_rows
        if cap is None or len(x) <= cap:
            return x, y
        idx = np.sort(np.random.RandomState(0).choice(len(x), size=cap, replace=False))
        return x[idx], y[idx]
 
    def _cols_of(self, shape):
        shape = tuple(shape)
        return 1 if len(shape) <= 1 else int(np.prod(shape[1:]))
 
    def _stored_cols(self, shape_str):
        try:
            return self._cols_of(ast.literal_eval(shape_str))
        except Exception:
            return None
 
    # ---- data similarity: which memory was learned on data that looks like this data?
    def _joint(self, x, y):
        x = np.asarray(self._to_array(x), dtype=np.float64)
        y = np.asarray(self._to_array(y), dtype=np.float64)
        if len(x) != len(y):
            raise ValueError(f"x has {len(x)} rows but y has {len(y)}")
        return np.hstack([x.reshape(len(x), -1), y.reshape(len(y), -1)])
        
 
    def data_similarity(self, x_a, y_a, x_b, y_b, max_rows=5000, noise_k=2.5, tau=0.25, eps=1e-12):
        """0..1: how alike two datasets are. Unlike linear CKA it does NOT need row i of one dataset to be the same
        example as row i of the other, so row order and sample size are irrelevant (CKA of identical data in another
        order scored 0.04).
 
        Each column of [x | y] is compared with the Wasserstein distance divided by the pooled standard deviation
        (a shift in standard deviations), and every pair of columns by the change in correlation (so a changed
        feature-target relationship counts too). Sampling noise shrinks like sqrt(1/n + 1/m), so differences below
        noise_k * sqrt(1/n + 1/m) are ignored column by column. The rest is combined as shift and
        similarity = 1 / (1 + (shift / tau)^2): 1.0 = no difference beyond noise, 0.5 = shift of tau (0.25 sd).
        threshold=0.9 therefore means 'differences of up to roughly 0.08 sd beyond noise'. Measured: same distribution
        scores ~1.0 for any n; a 0.5 sd shift in one feature ~0.7; 1 sd ~0.3; a changed correlation or label balance
        0.3-0.6. Blind spot: shifts under ~0.3 sd per feature at n=500 are not called out.
        Text columns are compared as ordinal codes, so this suits numeric data best."""
        A, B = self._joint(x_a, y_a), self._joint(x_b, y_b)
        if A.shape[1] != B.shape[1]:
            raise ValueError(f"datasets have {A.shape[1]} and {B.shape[1]} columns (x and y together)")
        for label, M in (("first", A), ("second", B)):
            problem = self._finite_problem(f"the {label} dataset", M)
            if problem:
                raise ValueError(problem)
        rng = np.random.RandomState(0)
        if len(A) > max_rows:
            A = A[np.sort(rng.choice(len(A), max_rows, replace=False))]
        if len(B) > max_rows:
            B = B[np.sort(rng.choice(len(B), max_rows, replace=False))]
        n, m, d = len(A), len(B), A.shape[1]
        if n < 10 or m < 10:
            return 0.0                                  # too few rows to say the two are alike
        floor = noise_k * np.sqrt(1.0 / n + 1.0 / m)
        excess = np.empty(d)
        for j in range(d):
            w = wasserstein_distance(A[:, j], B[:, j])
            sd = np.sqrt((A[:, j].var() + B[:, j].var()) / 2)
            shift = 0.0 if w <= eps else (w / sd if sd > eps else 10.0)
            excess[j] = max(0.0, shift - floor)
        total = np.mean(excess ** 2)
        if d > 1:
            with np.errstate(all="ignore"):
                ca = np.nan_to_num(np.corrcoef(A, rowvar=False))
                cb = np.nan_to_num(np.corrcoef(B, rowvar=False))
            off = ~np.eye(d, dtype=bool)
            total += np.mean(np.maximum(0.0, np.abs(ca - cb)[off] - floor) ** 2)
        return float(1.0 / (1.0 + (np.sqrt(total) / tau) ** 2))
 
    def _best_by_similarity(self, candidates, x_c, y_c):
        """(score, (name, params_json, version, fingerprint)) of the candidate whose data looks most like (x_c, y_c)."""
        best_score, best = -1.0, None
        for sample, name, params, version, fp in candidates:
            try:
                with np.load(io.BytesIO(bytes(sample)), allow_pickle=False) as data:
                    xd, yd = data['x'], data['y']
                score = self.data_similarity(x_c, y_c, xd, yd)
            except Exception as e:
                print(f'[!] Skipping unreadable memory {name!r}: {e}')
                continue
            if score > best_score + 1e-9:
                best_score, best = score, (name, params, version, fp)
        return best_score, best
 
    # ---- signed model blobs: a pickle runs code when loaded, so a blob is only unpickled if it carries a valid HMAC
    # made with a secret that is NOT in the database (blob_key=, env MODEL_MEMORY_KEY, or the '<db>.key' file).
    def _blob_secret(self, create=False):
        if self._blob_key is not None:
            return self._blob_key
        env = os.environ.get("MODEL_MEMORY_KEY")
        if env:
            return env.encode("utf-8")
        path = self.get_database_path(self.db_path) + ".key"
        if not os.path.exists(path) and create:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(secrets.token_hex(32).encode())
                print(f"[>] created the signing key {path!r} for pickled model blobs (keep it with the database, never share it)")
            except FileExistsError:
                pass                                   # another process just made it
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read().strip() or None
        return None
 
    def _sign_blob(self, secret, name, key, blob):
        mac = hmac.new(secret, digestmod=hashlib.sha256)
        for part in (name.encode("utf-8"), b"\0", key.encode("utf-8"), b"\0", bytes(blob)):
            mac.update(part)                           # bound to this row, so a blob cannot be moved to another
        return mac.hexdigest()
 
    def _blob_untrusted_reason(self, blob, name, key, params):
        """None if the blob may be unpickled, else why not."""
        if self.trust_blobs:
            return None
        expected = params.get("blob_hmac")
        if expected is None:
            return (f"memory {name!r} has an UNSIGNED model blob (saved by an older version, or its record was edited); "
                    "unpickling it could run arbitrary code. Re-save it, or build PipelineAssembly(trust_blobs=True) "
                    "if you fully trust this database.")
        secret = self._blob_secret(create=False)
        if secret is None:
            return (f"memory {name!r} is signed but no signing key was found (blob_key=, env MODEL_MEMORY_KEY, or "
                    f"'{self.get_database_path(self.db_path)}.key'), so it cannot be verified")
        if not hmac.compare_digest(self._sign_blob(secret, name, key, blob), expected):
            return (f"memory {name!r}: the blob's signature does not match (blob or record changed, or signed with "
                    "another key); not unpickling it")
        return None
 
    def _no_load(self, status, error=None):
        """Every failed load returns (None, None, None); last_status / last_error say which kind of failure it was."""
        self.last_match, self.last_status, self.last_error = None, status, error
        return None, None, None
 
    def load_model(self, x=None, y=None, like=None, threshold=0.9, allow_version_mismatch=False,
                   require_exact=True, strict=False):
        """Returns (model, imputer, scaler), or (None, None, None). After a call, last_status is one of
        'loaded', 'no_memory', 'version_mismatch', 'no_exact_match', 'below_threshold', 'restore_failed',
        'invalid_data', 'untrusted_blob' (last_error holds the reason for the last three), and last_match is None
        unless this call loaded something. strict=True re-raises those errors instead of returning None.
        threshold: with require_exact=False, the minimum data_similarity (0..1) for a memory to be accepted."""
        if y is None and x is not None and like is not None:
            if self.spec_for(like).task == "anomaly":
                y = np.zeros(len(x))            # same placeholder that save_model used
        samples_none = x is None or y is None or like is None
        if samples_none:
            raise TypeError('[>] Some samples are None or model instance is missing, cannot proceed to save models')
    
        if self.db_path is None:
            raise TypeError('[>] Path to database is missing, consider call PipelineAssembly.init_db(db_path)')
        if x is None or y is None or like is None:
            raise ValueError("[>] load_model needs x= and y= (the training data) and like= "
                             "(a model instance, class, Pipeline or registered key)")
        self.last_match = self.last_status = self.last_error = None
        self._closest = None
        try:
            with closing(self.init_db(self.db_path)) as conn:
                return self._load_model(conn, x, y, like, threshold, allow_version_mismatch, require_exact, strict)
        finally:                                    # also runs when strict=True raises
            self._record_load(like)

    def _record_load(self, like):
        try:
            name, score = self._closest or (None, None)
            match = self.last_match
            LoadHistory(self.get_database_path(self.db_path)).record(
                model_name=LoadHistory.model_name(like),
                model_key=self._storage_key(like, self.spec_for(like)),
                status=self.last_status or "error",
                chosen_memory=match["name"] if match else None,
                closest_memory=name,
                similarity=None if score is None else float(score),
                detail=self.last_error)
        except Exception as e:
            print(f"[!] could not write load history: {type(e).__name__}: {e}")
        

    def _elasticnet_dump(self, m):
        params, blob = self._linear_dump(m)
        params["kind"] = "elasticnet"
        params["n_iter"] = np.asarray(m.n_iter_).tolist()
        params["dual_gap"] = np.asarray(m.dual_gap_).tolist()
        return params, blob

    def _elasticnet_restore(self, p, blob):
        model = self._linear_restore(p, blob, cls=ElasticNet)
        # the dummy fit left its own values here
        for name in ("n_iter", "dual_gap"):
            setattr(model, name + "_", np.asarray(p[name]) if isinstance(p[name], list) else p[name])
        return model
        
 
    def _load_model(self, conn, x, y, like, threshold, allow_version_mismatch, require_exact, strict):
        spec = self.spec_for(like)
        key = self._storage_key(like, spec)
        x_c, y_c = self._impute_median(x), self._impute_median(y)
        for label, arr in (("x", x_c), ("y", y_c)):
            problem = self._finite_problem(label, arr)
            if problem:
                print(f"[!] cannot look for a memory: {problem}")
                if strict:
                    raise ValueError(problem)
                return self._no_load('invalid_data', problem)
        fingerprint = self._fingerprint(x, y)
     
        # the blob column is not selected: only the small CKA samples are needed to rank
        # candidates, and a forest blob can be tens of MB per row.
        # newest first, on an exact CKA tie the most recent memory wins.
        # candidates: same model type and the same NUMBER OF COLUMNS (similarity does not need the same number of rows)
        raw = conn.execute("""SELECT model_sample, memory_name, params, sklearn_version, data_fingerprint,
                                     x_shape, y_shape
                              FROM model_memory
                              WHERE model_type = ?
                              ORDER BY created_at DESC, rowid DESC""", (key,)).fetchall()
        want = (self._cols_of(x_c.shape), self._cols_of(y_c.shape))
        rows = [r[:5] for r in raw if (self._stored_cols(r[5]), self._stored_cols(r[6])) == want]
 
        if not rows:
            print(f'[>] No {key} memory found matching samples')
            return self._no_load('no_memory')
     
        candidates = []
        for row in rows:
            if spec.uses_blob and row[3] != sklearn.__version__ and not allow_version_mismatch:
                print(f"[!] Skipping {row[1]!r}: saved with scikit-learn {row[3]}, "
                      f"{sklearn.__version__} is installed (allow_version_mismatch=True to try)")
                continue
            candidates.append(row)
        if not candidates:
            return self._no_load('version_mismatch')
 
        exact_row = next((r for r in candidates if r[4] is not None and r[4] == fingerprint), None)
        if exact_row is not None:
            best, best_score, exact = exact_row[1:], 1.0, True
            self._closest = (best[0], 1.0)
        else:
            best_score, best = self._best_by_similarity(candidates, x_c, y_c)
            self._closest = (best[0], best_score) if best is not None else None
            exact = None if (best is not None and best[3] is None) else False
            if require_exact:
                if best is None:
                    print(f'[>] No EXACT data match for {key} (require_exact=True), returning None.')
                else:
                    why = ("it was saved before data fingerprints existed, so its identity is unknown"
                           if exact is None else "the data is not identical")
                    print(f"[>] No EXACT data match for {key}. The closest memory {best[0]!r} (Similarity: {best_score:.1%}) "
                          f"is not accepted: {why} (require_exact=True), returning None.")
                return self._no_load('no_exact_match')
     
        if best is None or best_score < threshold:
            print(f'[>] No matching saved {key} model found (score={best_score}), returning None.')
            return self._no_load('below_threshold')
     
        name, params_json, version, stored_fp = best
        p = json.loads(params_json)
        if version != sklearn.__version__:
            print(f"[!] {name!r} was saved with scikit-learn {version}, running {sklearn.__version__}")
     
        try:
            blob = None
            if spec.uses_blob:
                row = conn.execute("SELECT model_blob FROM model_memory WHERE memory_name = ?",
                                   (name,)).fetchone()
                blob = row[0] if row else None
                if blob is not None:                 # verify BEFORE anything unpickles it
                    why = self._blob_untrusted_reason(blob, name, key, p)
                    if why:
                        print(f"[!] {why}")
                        if strict:
                            raise PermissionError(why)
                        return self._no_load('untrusted_blob', why)
            model = spec.restore(p, blob)
            if model is None:
                return self._no_load('restore_failed', 'the restore function returned None (see the messages above)')
            imputer = scaler = None
            if spec.needs_preproc and p.get('preproc_kind') == "column_transformer":
                need = p["column_transformer"]["input_columns"]
                have = list(x.columns) if hasattr(x, "columns") else None
                if have != need:                     # the ColumnTransformer selects columns by NAME
                    raise ValueError(f"this memory expects the DataFrame columns {need}, but the data has {have}")
                imputer = self._ct_from_dict(p["column_transformer"])     # travels in the imputer's slot
            elif spec.needs_preproc:
                imputer, scaler = self._preproc_from_dict(p)
        except Exception as e:      # a memory is a shortcut, never a reason to crash the run
            print(f"[!] Could not restore {name!r}: {type(e).__name__}: {e}")
            if strict:
                raise
            return self._no_load('restore_failed', f"{type(e).__name__}: {e}")
     
        self.last_status, self.last_error = "loaded", None
        self.last_match = {"name": name, "key": key, "exact": exact, "similarity": best_score, "cka": best_score,   # "cka": old name, same number
                           
                           "fingerprint": stored_fp[:12] if stored_fp else None}
        if exact:
            print(f"[>] loaded {key} memory {name!r} (exact data match with similarity: {best_score:.1%})")
        elif exact is None:
            print(f"[>] loaded {key} memory {name!r} (Similarity: {best_score:.1%}; saved before data fingerprints existed, "
                  "so whether the data is identical is unknown)")
        else:
            print(f"[>] loaded {key} memory {name!r} (SIMILAR data, not identical: Similarity {best_score:.1%})")
        return model, imputer, scaler
     
     
 
    def list_memories(self, conn=None):
        db_path = self.db_path
        if db_path is None:
            raise TypeError('[>] Path to database is missing, consider call PipelineAssembly.init_db(db_path)')
        if conn is None:
            with closing(self.init_db(db_path)) as conn:
                rows = conn.execute("""SELECT memory_name, model_type, x_shape, y_shape, sklearn_version,
	                                          created_at, LENGTH(model_sample) + COALESCE(LENGTH(model_blob), 0)
	                                   FROM model_memory ORDER BY created_at DESC, rowid DESC""").fetchall()
        else:
            rows = conn.execute("""SELECT memory_name, model_type, x_shape, y_shape, sklearn_version,
	                                          created_at, LENGTH(model_sample) + COALESCE(LENGTH(model_blob), 0)
	                                   FROM model_memory ORDER BY created_at DESC, rowid DESC""").fetchall()
			                       
        w = max([len(r[0]) for r in rows] + [4]) + 2
        wt = max([len(r[1]) for r in rows] + [4]) + 2          # composite keys are long: transformed_target:ridge/standard
        print(f"{'name':<{w}}{'type':<{wt}}{'x':<14}{'y':<9}{'sklearn':<9}{'KB':>8}  created")
        for n, t, xs, ys, v, c, size in rows:
            print(f"{n:<{w}}{t:<{wt}}{xs:<14}{ys:<9}{str(v):<9}{(size or 0) / 1024:>8.1f}  {c}")
        return rows
 
    def grow_forest(self, model, X, y, extra_trees=100, max_trees=1000):
        """
        A forest cannot be nudged like an MLP. warm_start keeps every old tree untouched
        and ADDS trees trained on (X, y); the vote averages old and new trees.
        Good for more data of the same kind, bad for data that has changed.
        max_trees stops the saved forest growing a little more on every run.
        The new data must contain every class the forest knows (trees of different widths cannot vote together).
        """
        self._check_update_classes(model, y, partial=False)
        n_new = min(extra_trees, max_trees - len(model.estimators_))
        if n_new <= 0:
            print(f"[>] forest already has {len(model.estimators_)} trees (max_trees={max_trees}); not growing")
            return model
        if model.class_weight == "balanced":
            # frozen from this batch. 'balanced_subsample' is left alone: the forest recomputes it per bootstrap sample.
            model.set_params(class_weight=self._balanced_weights(model.classes_, y))
        model.set_params(warm_start=True,
                         n_estimators=len(model.estimators_) + n_new,
                         oob_score=False)      # OOB is meaningless once old trees meet new rows
        model.fit(X, y)
        return model
 
    def _grow(self, model, X, y, extra_trees=100, max_trees=1000, **_):
        self.grow_forest(model, X, y, extra_trees=extra_trees, max_trees=max_trees)
     
     
     
    def _iforest_update(self, model, X, y=None, extra_trees=50, max_trees=1000, **_):
        """Keep the old trees and add new ones grown on X. y is ignored (IsolationForest is unsupervised).
        With contamination != 'auto', offset_ (the anomaly cut-off) is recomputed from THIS batch only."""
        if X.shape[1] != model.n_features_in_:
            raise ValueError(f"the model expects {model.n_features_in_} features, got {X.shape[1]}")
        n_new = min(extra_trees, max_trees - len(model.estimators_))
        if n_new <= 0:
            print(f"[>] forest already has {len(model.estimators_)} trees (max_trees={max_trees}); not growing")
            return
        # scores are normalised by ONE max_samples_, so new trees must use the same sample size as the old ones
        if len(X) < model.max_samples_:
            raise ValueError(f"update needs at least {model.max_samples_} rows (the old trees' sample size), "
                             f"got {len(X)}")
        model.set_params(warm_start=True, max_samples=int(model.max_samples_),
                         n_estimators=len(model.estimators_) + n_new)
        model.fit(X)

    # ---------------------------------------------------------------- pipelines
    def _split_pipeline(self, obj):
        """Fitted Pipeline -> (final model, imputer, scaler), found by CLASS. The order is checked too, because
        a loaded memory always rebuilds imputer -> scaler."""
        if hasattr(obj, "best_estimator_"):
            obj = obj.best_estimator_
        if not isinstance(obj, Pipeline):
            return obj, None, None
        imputer = scaler = None
        cts, extra, roles = [], [], []
        for step_name, step in obj.steps[:-1]:
            if isinstance(step, SimpleImputer):
                if imputer is not None:
                    raise ValueError("[>] the pipeline has more than one SimpleImputer; only one can be stored")
                imputer = step
                roles.append("imputer")
            elif isinstance(step, StandardScaler):
                if scaler is not None:
                    raise ValueError("[>] the pipeline has more than one StandardScaler; only one can be stored")
                scaler = step
                roles.append("scaler")
            elif isinstance(step, ColumnTransformer):
                cts.append(step)
            else:
                extra.append(f"{step_name}={type(step).__name__}")
        if extra:
            raise ValueError("[>] the pipeline has steps this memory cannot store: "
                             + ", ".join(extra))
        if cts:
            if len(cts) > 1 or imputer is not None or scaler is not None:
                raise ValueError("use EITHER one ColumnTransformer OR separate imputer+scaler steps, not a mix")
            self._ct_parts(cts[0])                   # validate NOW, with a precise message
            return obj.steps[-1][1], cts[0], None    # the ColumnTransformer travels in the imputer's slot
        if roles == ["scaler", "imputer"]:
            raise ValueError("[>] the pipeline scales BEFORE it imputes, but a memory rebuilds imputer -> scaler, "
                             "so predictions would change. Put the SimpleImputer first.")
        self._check_preproc(imputer, scaler)
        return obj.steps[-1][1], imputer, scaler
 
    def new_pipeline(self, model, X=None, categorical=None):
        """Fresh, unfitted pipeline with the preprocessing this model type uses."""
        spec = self.spec_for(model)
        cat_cols = categorical
        if cat_cols is None and X is not None and hasattr(X, "select_dtypes"):
            cat_cols = list(X.select_dtypes(exclude="number").columns)
        if not cat_cols:
            if spec.needs_preproc:
                return Pipeline([("imputer", SimpleImputer(strategy="median")),
                                 ("scaler", StandardScaler()),
                                 ("model", model)])
            return Pipeline([("model", model)])
        if X is None or not hasattr(X, "columns"):
            raise ValueError("categorical columns need X= (a DataFrame) so the numeric columns are known")
        if not spec.needs_preproc:
            raise ValueError(f"{spec.key} memories do not store preprocessing, so text columns cannot be one-hot "
                             "encoded for them yet. Use a model that stores its preprocessing, or encode first.")
        missing = [c for c in cat_cols if c not in X.columns]
        if missing:
            raise ValueError(f"categorical columns not in X: {missing}")
        num_cols = [c for c in X.columns if c not in cat_cols]
        branches = []
        if num_cols:
            branches.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                              ("scaler", StandardScaler())]), num_cols))
        branches.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols)))
        # sparse_threshold=0: the model always receives a dense array, whatever the data
        return Pipeline([("prep", ColumnTransformer(branches, remainder="drop", sparse_threshold=0)),
                         ("model", model)])
     
     
    def build_pipeline(self, model, imputer=None, scaler=None):
        """Pipeline from loaded, already-fitted pieces."""
        if isinstance(imputer, ColumnTransformer):
            return Pipeline([("prep", imputer), ("model", model)])
        steps = []
        if imputer is not None:
            steps.append(("imputer", imputer))
        if scaler is not None:
            steps.append(("scaler", scaler))
        return Pipeline(steps + [("model", model)])
     
     
    def _update_traits(self, model, spec):
        kind, partial = spec.update_kind, spec.partial_classes
        if kind == "inherit":                                   # TransformedTargetRegressor: its inner regressor decides
            inner = self.spec_for(model.regressor_)
            kind, partial = inner.update_kind, inner.partial_classes
        return kind, partial
 
    def update(self, pipe, X, y, replay=None, forget_ok=False, **kw):
        """Preprocess with the LOADED imputer/scaler, then apply the model's own update rule.
        How much of the old fit survives depends on the model (spec.update_kind):
          continue : MLP, SGD, RandomForest start from the saved weights/trees and keep them.
          refit    : LinearRegression, Ridge, LogisticRegression have no incremental rule, so update() REFITS on the
                     new data only and the old fit is forgotten. That warns, unless you pass
                     replay=(X_old, y_old) (old + new are fitted together) or forget_ok=True.
        A batch with labels the model never saw, or (except for SGD) without some known class, is refused."""
        model = pipe.steps[-1][1]
        spec = self.spec_for(model)
        kind, partial = self._update_traits(model, spec)
        if kind == "refit":
            if replay is not None:
                X, y = self._concat_replay(replay, X, y)
            elif not forget_ok:
                warnings.warn(f"{type(model).__name__} cannot learn incrementally: update() REFITS it on the new data "
                              "only and forgets what the saved fit learned. Pass replay=(X_old, y_old) to fit old + "
                              "new together, or forget_ok=True if refitting is what you want.", stacklevel=2)
        elif replay is not None:
            warnings.warn(f"replay= ignored: {type(model).__name__} continues from its saved state", stacklevel=2)
        if kind is not None:
            self._check_update_classes(model, y, partial)
        Xt = X if len(pipe.steps) == 1 else pipe[:-1].transform(X)
        spec.update(model, Xt, y, **kw)
        return pipe
 
    # ---------------------------------------------------------------- save / load
    def _name_digest(self, fingerprint, X):
        """What identifies a memory: the fingerprint of the raw data (values AND where the NaN are) plus the column
        NAMES, which the fingerprint leaves out. Hashing the median-imputed arrays instead would give a dataset with a
        NaN and the same dataset with that NaN already filled by the median one name, so the second save replaced the
        first."""
        h = hashlib.sha256(fingerprint.encode())
        if hasattr(X, "columns"):
            h.update(json.dumps([str(c) for c in X.columns]).encode("utf-8"))
        return h.hexdigest()
 
    def _auto_name(self, conn, key, digest):
        """<model key>_<digest prefix>; the prefix grows if that name is taken by a different dataset, so a save can
        only ever replace the memory of the SAME data."""
        base = key.replace(':', '_').replace('/', '_')
        for n in (12, 16, 24, 32, 64):
            cand = f"{base}_{digest[:n]}"
            row = conn.execute("SELECT params FROM model_memory WHERE memory_name = ?", (cand,)).fetchone()
            if row is None:
                return cand
            try:
                if json.loads(row[0]).get("name_digest") == digest:
                    return cand                                   # the same data: replace it
            except Exception:
                pass
        raise RuntimeError("could not find a free memory name")
    
    
    
    def suggest_metrics(self, y, prefer=None, use_probabilities=False, cv=5, stratified=True):
        """
        y                 : target labels (array / Series), 1-D
        prefer            : None, "recall" (missing a positive is worse) or
                            "precision" (false alarms are worse)
        use_probabilities : True if you will use predict_proba values themselves
                            (risk scores, thresholds, ranking), not just the labels
        cv                : the number of folds you would like (>= 2)
        stratified        : False if you will pass a plain KFold / ShuffleSplit instead of the default
                            stratified folds an integer cv gives classifiers. Then a class can be missing
                            from a validation fold, so metrics that need every class are dropped or flagged.
        If the two labels are not 0/1, scoring is a dict whose f1/precision/recall/average_precision entries
        are scorers with pos_label set (the larger label, predict_proba's second column).
        """
        if prefer not in (None, "recall", "precision"):
            raise ValueError("prefer must be None, 'recall' or 'precision'")
        if cv < 2:
            raise ValueError("cv must be at least 2")
 
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError("multioutput targets are not supported: y must be 1-D")
        classes, counts = np.unique(y, return_counts=True)
        k, n = len(classes), len(y)
        if k < 2:
            raise ValueError("y has only one class")
 
        ratio = counts.max() / counts.min()
        if ratio < 1.5:
            balance = "balanced"
        elif ratio < 3:
            balance = "mildly imbalanced"
        else:
            balance = "strongly imbalanced"
        imbalanced = balance != "balanced"
 
        reasons = [f"{k} classes, {n} samples, {balance} "
                   f"(largest/smallest class = {ratio:.1f}x)"]
        warns = []
 
        # ---- stratified CV needs every class to appear in every fold
        safe_cv = int(min(cv, counts.min()))
        if safe_cv < 2:
            raise ValueError("The smallest class has fewer than 2 samples; "
                             "cross-validation is impossible.")
        if safe_cv < cv:
            warns.append(f"smallest class has only {counts.min()} samples, "
                         f"cv lowered from {cv} to {safe_cv}")
        if n < 300:
            warns.append(f"only {n} samples: every score is noisy, "
                         "prefer repeated CV and don't over-trust small gaps")
 
        binary = k == 2
        pos_label = None
        if binary and not set(classes.tolist()) <= {0, 1, False, True}:
            pos_label = classes[1]
            warns.append(f"labels are {classes.tolist()}, not 0/1: f1, precision, recall and average_precision "
                         f"are returned as scorers with pos_label={pos_label!r} (the larger label, which is also "
                         "predict_proba's second column), so they work as they are.")
 
        # ---------------------------------------------------------- choose primary
        if use_probabilities:
            primary = "neg_log_loss"
            reasons.append("you use the probabilities themselves, so log loss "
                           "(quality of the probabilities) is the primary metric")
        elif prefer in ("recall", "precision"):
            primary = prefer if binary else f"{prefer}_macro"
            other = "precision" if prefer == "recall" else "recall"
            reasons.append(f"{prefer} chosen because you said it matters most")
            warns.append(f"{prefer} alone can be gamed (predict everything as "
                         f"positive for recall); {other} is kept in scoring "
                         "so you can see the trade-off")
        elif binary:
            if not imbalanced:
                primary = "accuracy"
                reasons.append("balanced binary data: accuracy is honest and easy to read")
            else:
                primary = "f1"
                reasons.append("imbalanced binary data: accuracy would reward "
                               "ignoring the rare class, so F1 on the positive class")
        else:
            if not imbalanced:
                primary = "accuracy"
                reasons.append("balanced multiclass data: accuracy is honest")
            else:
                primary = "f1_macro"
                reasons.append("imbalanced multiclass data: macro-F1 gives every "
                               "class equal weight")
 
        # ------------------------------------------------- supporting metrics
        extra = []
        if binary:
            if imbalanced:
                extra += ["f1", "average_precision", "roc_auc",
                          "balanced_accuracy", "matthews_corrcoef"]
            else:
                extra += ["f1", "roc_auc"]
            if prefer or imbalanced:
                extra += ["precision", "recall"]
        else:
            extra += ["f1_macro", "roc_auc_ovr"]
            if imbalanced:
                extra += ["balanced_accuracy", "matthews_corrcoef"]
            if prefer:
                extra += ["precision_macro", "recall_macro"]
        extra.append("neg_log_loss")         # cheap to compute, good to watch
 
        scoring = [primary] + [m for m in dict.fromkeys(extra) if m != primary]
        if "accuracy" not in scoring:
            scoring.append("accuracy")       # always useful as a familiar baseline
 
        # ---------------------------------------------------- feasibility checks
        # With stratified folds (an integer cv) every class is in every validation fold, because
        # safe_cv <= the smallest class. A plain KFold gives no such guarantee.
        if not stratified:
            if "roc_auc_ovr" in scoring and primary != "roc_auc_ovr":
                scoring.remove("roc_auc_ovr")
                warns.append("roc_auc_ovr dropped: without stratified folds a class can be missing from a fold")
            risky = [m for m in ("roc_auc", "average_precision", "neg_log_loss") if m in scoring]
            if risky:
                warns.append(f"{risky} raise an error on a fold that lacks a class: use stratified folds "
                             "(an integer cv, or StratifiedKFold)")
        probability_metrics = {"roc_auc", "roc_auc_ovr", "average_precision", "neg_log_loss"}
        if probability_metrics & set(scoring):
            reasons.append("roc_auc*, average_precision and neg_log_loss need "
                           "predict_proba: MLPClassifier has it, but SVC() needs "
                           "probability=True")
 
        if pos_label is not None:
            label_scorers = {
                "f1": make_scorer(f1_score, pos_label=pos_label),
                "precision": make_scorer(precision_score, pos_label=pos_label, zero_division=0),
                "recall": make_scorer(recall_score, pos_label=pos_label, zero_division=0),
                "average_precision": make_scorer(average_precision_score, pos_label=pos_label,
                                                 response_method=("decision_function", "predict_proba")),
            }
            scoring = {m: label_scorers.get(m, m) for m in scoring}
 
        return MetricAdvice(primary, scoring, safe_cv, reasons, warns)
 
    # ---- linear regression (JSON) ----
    def _linear_dump(self, m):
        linear_hyper = self.linear_hyper          # None = store every setting (alpha, solver, ...)
        return {
            "kind": "linear_regression",
            # no "classes": a regressor has none. np.asarray because intercept_ is a plain
            # float (no .tolist()) when fit_intercept=False, and an array for multi-output.
            "coef": np.asarray(m.coef_).tolist(),
            "intercept": np.asarray(m.intercept_).tolist(),
            "n_features": int(m.n_features_in_),
            "rank": int(m.rank_) if hasattr(m, "rank_") else None,
            "singular": np.asarray(m.singular_).tolist() if hasattr(m, "singular_") else None,
            "hyper": self._json_safe(m.get_params(), linear_hyper, defaults=self._default_params(m)),
        }, None
 
    def _linear_restore(self, p, blob, cls=LinearRegression):
        valid = cls().get_params()
        hyper = {k: v for k, v in self._json_restore(p.get("hyper", {})).items() if k in valid}
        if isinstance(hyper.get("alpha"), list):
            hyper["alpha"] = np.array(hyper["alpha"])
        # The dummy fit below runs on zeros. A solver such as sag/saga divides by the data's scale (0 here) and raises
        # ZeroDivisionError, so the dummy fit uses solver="auto" and the real solver is put back afterwards.
        real_solver = hyper.get("solver")
        model = cls(**({**hyper, "solver": "auto"} if "solver" in valid else hyper))
        
        coef = np.array(p["coef"], dtype=float)
        n_targets = coef.shape[0] if coef.ndim == 2 else None      # 2-D coef_ = several targets
        X_dummy = np.zeros((2, p["n_features"]))
        y_dummy = np.zeros(2) if n_targets is None else np.zeros((2, n_targets))
        model.fit(X_dummy, y_dummy)                  # builds sklearn's own bookkeeping
        if real_solver is not None:
            model.set_params(solver=real_solver)
 
        model.coef_ = coef
        intercept = np.array(p["intercept"], dtype=float)
        model.intercept_ = float(intercept) if intercept.ndim == 0 else intercept
        if p.get("rank") is not None:                # the dummy fit left meaningless values here
            model.rank_ = p["rank"]
        if p.get("singular") is not None:
            model.singular_ = np.array(p["singular"])
        return model
    
 
    def model_keys(self, task=None):
        """Registered model keys in registration order, optionally only one task
        ("classification" / "regression")."""
        return [k for k, s in self._REGISTRY.items() if task is None or s.task == task]
 
    @staticmethod
    @contextmanager
    def strict_feature_names():
        """Inside this block scikit-learn's "X does not have valid feature names" warning is an ERROR, which catches
        a DataFrame-trained model being fed a bare array. It used to be switched on for the whole process the moment
        this module was imported; now it is opt-in and ends with the block:
            with PipelineAssembly.strict_feature_names():
                pipe.predict(X)"""
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*valid feature names.*")
            yield
