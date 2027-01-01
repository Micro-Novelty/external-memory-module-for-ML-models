"""PipelineAssembly vs joblib. Use --quick for a smoke test.
Needs: pipeline_assembly.py (or AbstractIntegratedModule) scikit-learn joblib matplotlib"""
import argparse, contextlib, csv, gc, io, os, platform, sqlite3, sys, tempfile, time, traceback
from statistics import median

import joblib, numpy as np, sklearn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

try:                                    # the local file first, then the installed package
    from pipeline_assembly import PipelineAssembly
except ModuleNotFoundError as e:
    if e.name != "pipeline_assembly":   # a missing dependency, not a missing module
        raise
    from AbstractIntegratedModule import PipelineAssembly

MODELS = {
    "logreg": lambda: LogisticRegression(max_iter=1000),
    "forest": lambda: RandomForestClassifier(50, max_depth=10, random_state=0),
}
failures = []

def quiet(fn):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()

def timed(fn):
    gc.collect()                        # keep earlier garbage out of the measurement
    start = time.perf_counter()
    out = quiet(fn)
    return time.perf_counter() - start, out

def record_failure(case, error):
    failures.append({"case": case, "error": f"{type(error).__name__}: {error}"})
    print(f"FAILED {case}", file=sys.stderr)
    traceback.print_exc()

def new_pa(folder, name="bench.db"):
    pa = PipelineAssembly(db_dir=folder)
    quiet(lambda: pa.init_db(name).close())
    for key, make in MODELS.items():
        quiet(lambda: pa.register(type(make()), key))
    return pa

def load(pa, X, y, cls):
    model, imputer, scaler = pa.load_model(X, y, like=cls)
    if model is None:
        raise RuntimeError(f"load failed: {pa.last_status} ({pa.last_error})")
    return pa.build_pipeline(model, imputer, scaler)

def check_same(expected, actual, X, label):
    """Explicit raise (assert vanishes under python -O); rows taken from the whole dataset."""
    sample = X[np.linspace(0, len(X) - 1, min(len(X), 5000), dtype=int)]
    if not np.array_equal(expected.classes_, actual.classes_):
        raise RuntimeError(f"{label}: classes differ")
    if not np.allclose(expected.predict_proba(sample), actual.predict_proba(sample)):
        raise RuntimeError(f"{label}: predictions differ")

def run_once(X, y, make):
    cls, t = type(make()), {}
    with tempfile.TemporaryDirectory() as d:
        pa = new_pa(d)
        t["retrain_s"], pipe = timed(lambda: pa.new_pipeline(make()).fit(X, y))
        # compress=0 is joblib's default; compress=3 matches what PA uses for forest blobs
        for tag, level in (("joblib", 0), ("joblib_c3", 3)):
            path = os.path.join(d, f"{tag}.joblib")
            t[f"{tag}_save_s"] = timed(lambda: joblib.dump(pipe, path, compress=level))[0]
            t[f"{tag}_load_s"], restored = timed(lambda: joblib.load(path))
            t[f"{tag}_bytes"] = os.path.getsize(path)
            check_same(pipe, restored, X, tag)
        t["pa_save_s"], name = timed(lambda: pa.save_model(X=X, Y=y, model=pipe))
        t["pa_load_s"], loaded = timed(lambda: load(pa, X, y, cls))
        if pa.last_match["name"] != name or not pa.last_match["exact"]:
            raise RuntimeError(f"PA loaded the wrong memory: {pa.last_match}")
        check_same(pipe, loaded, X, "PA")
        t["pa_bytes"] = os.path.getsize(os.path.join(d, "bench.db"))
    return t

def bench_rows(rows, repeats, path):
    """Benchmarks 1-3: save/load time, load vs retrain, file size."""
    results = []
    for key, make in MODELS.items():    # warm-up: first-call costs are not measured
        try:
            run_once(*make_classification(500, 20, n_informative=10, random_state=0), make)
        except Exception as e:
            record_failure(f"warm-up {key}", e)
    for n in rows:
        for key, make in MODELS.items():
            try:
                X, y = make_classification(n, 20, n_informative=10, random_state=0)
                runs = [run_once(X, y, make) for _ in range(repeats)]
            except Exception as e:      # includes MemoryError: keep the other cases
                record_failure(f"{key}, {n} rows", e)
                continue
            results.append({"rows": n, "model": key,
                            **{k: median(r[k] for r in runs) for k in runs[0]}})
            write_csv(path, results)    # saved after every case, so a crash loses little
            print(results[-1], flush=True)
    return results

def bench_lookup(counts, repeats, csv_path):
    """Benchmark 4: load the oldest memory as the database fills up."""
    results, saved = [], 0
    with tempfile.TemporaryDirectory() as d:
        pa, first = new_pa(d), None
        path = os.path.join(d, "first.joblib")
        for count in sorted(set(counts)):
            try:
                while saved < count:
                    X, y = make_classification(500, 20, n_informative=10, random_state=saved)
                    pipe = pa.new_pipeline(MODELS["logreg"]()).fit(X, y)
                    name = quiet(lambda: pa.save_model(X=X, Y=y, model=pipe))
                    if first is None:
                        first = (X, y, pipe, name)
                        joblib.dump(pipe, path)
                    saved += 1
                with contextlib.closing(sqlite3.connect(os.path.join(d, "bench.db"))) as conn:
                    stored = conn.execute("SELECT COUNT(*) FROM model_memory").fetchone()[0]
                if stored != count:
                    raise RuntimeError(f"expected {count} memories, database holds {stored}")
                X, y, original, name = first
                pa_times = []
                for _ in range(repeats):
                    sec, loaded = timed(lambda: load(pa, X, y, LogisticRegression))
                    if pa.last_match["name"] != name:
                        raise RuntimeError(f"loaded the wrong memory: {pa.last_match}")
                    check_same(original, loaded, X, "PA lookup")
                    pa_times.append(sec)
                joblib_s = median(timed(lambda: joblib.load(path))[0] for _ in range(repeats))
            except Exception as e:      # later counts build on this one, so stop here
                record_failure(f"lookup, {count} memories", e)
                break
            results.append({"memories": count, "pa_load_s": median(pa_times), "joblib_load_s": joblib_s})
            write_csv(csv_path, results)
            print(results[-1], flush=True)
    return results

def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def plot(path, results, x, series, ylabel):
    if not results:
        return
    fig, axes = plt.subplots(1, len(MODELS), figsize=(11, 4), sharey=True, squeeze=False)
    for ax, key in zip(axes[0], MODELS):
        data = sorted((r for r in results if r["model"] == key), key=lambda r: r[x])
        ax.set(title=key if data else f"{key} (no results)", xlabel=x, xscale="log", yscale="log")
        ax.grid(alpha=0.3)
        for column, label in series:
            if data:
                ax.plot([r[x] for r in data], [r[column] for r in data], marker="o", label=label)
        if data:
            ax.legend()
    axes[0][0].set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_lookup(path, results):
    if not results:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for column, label in [("pa_load_s", "PA lookup + load"), ("joblib_load_s", "joblib, known filename")]:
        ax.plot([r["memories"] for r in results], [r[column] for r in results], marker="o", label=label)
    ax.set(xscale="log", yscale="log", xlabel="memories in database", ylabel="seconds")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    # a quick smoke test must not overwrite the results of a full run
    folder = args.out or ("benchmark_results_quick" if args.quick else "benchmark_results")
    os.makedirs(folder, exist_ok=True)
    out = lambda name: os.path.join(folder, name)
    for stale in ("by_rows.csv", "lookup.csv", "failures.csv", "1_save_load.png",
                  "2_load_vs_retrain.png", "3_file_size.png", "4_lookup.png"):
        with contextlib.suppress(FileNotFoundError):
            os.remove(out(stale))

    rows = [1000, 5000] if args.quick else [1000, 10_000, 100_000, 1_000_000]
    counts = [1, 10] if args.quick else [1, 10, 100, 1000]
    repeats = 2 if args.quick else 5

    env = (f"Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
           f"joblib {joblib.__version__}, numpy {np.__version__}, {platform.platform()}, "
           f"{os.cpu_count()} CPUs, {repeats} repeats (median)\n"
           f"PipelineAssembly from {sys.modules[PipelineAssembly.__module__].__file__}\n"
           "pa_bytes is the database only (not the history or key file); PA keeps at most "
           "5000 sample rows per memory by default.")
    print(env)
    with open(out("environment.txt"), "w", encoding="utf-8") as f:
        f.write(env + "\n")

    main = bench_rows(rows, repeats, out("by_rows.csv"))
    plot(out("1_save_load.png"), main, "rows",
         [("joblib_save_s", "joblib save"), ("joblib_c3_save_s", "joblib c3 save"), ("pa_save_s", "PA save"),
          ("joblib_load_s", "joblib load"), ("joblib_c3_load_s", "joblib c3 load"), ("pa_load_s", "PA load")],
         "seconds")
    plot(out("2_load_vs_retrain.png"), main, "rows",
         [("retrain_s", "retrain"), ("pa_load_s", "PA load")], "seconds")
    plot(out("3_file_size.png"), main, "rows",
         [("joblib_bytes", "joblib file"), ("joblib_c3_bytes", "joblib c3 file"), ("pa_bytes", "PA database")],
         "bytes")
    plot_lookup(out("4_lookup.png"), bench_lookup(counts, repeats, out("lookup.csv")))

    if failures:
        write_csv(out("failures.csv"), failures)
        sys.exit(f"{len(failures)} case(s) failed, see {out('failures.csv')}")
