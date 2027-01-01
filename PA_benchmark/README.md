# PipelineAssembly vs joblib: `--quick` results

*Generated results below are from [benchmark_script](pipeline_assembly_benchmark.py) script, consider use this script to reproduce the results yourself.*
> **Honest Note:** The provided python benchmark script we have provided may contain any wrong results regarding PipelineAssembly vs joblib behavior that may appear only in edge cases, feel free to report it in issues.

___________________________________________________________________________________

### Quick usage to use the script
**Using `--quick` command:**
```
python benchmark_pipeline_assembly.py --quick
```

The charts are saved in `benchmark_results_quick/`. The numbers below come from one test run (Python 3.12.3, scikit-learn 1.9.1, joblib 1.6.0, 1 CPU, median of 2 repeats). Your timings will differ, so check them against your own `by_rows.csv` and `lookup.csv`.

**How to read the charts:** lower is better. Both axes are logarithmic, so a small visual gap can be a large difference. The first three charts have one panel per model (`logreg`, `forest`). "joblib" is uncompressed; "joblib c3" uses `compress=3`.

## 1. Save and load time (`1_save_load.png`)

PipelineAssembly (PA) was slower than joblib in every case.

| Model, rows | PA save | joblib / c3 save | PA load | joblib / c3 load |
|---|---|---|---|---|
| logreg, 1,000 | 9.3 ms | 0.9 / 1.0 ms | 6.5 ms | 0.6 / 0.7 ms |
| logreg, 5,000 | 35 ms | 0.9 / 1.0 ms | 10 ms | 0.6 / 0.7 ms |
| forest, 1,000 | 30 ms | 11 / 20 ms | 18 ms | 9 / 11 ms |
| forest, 5,000 | 69 ms | 12 / 31 ms | 27 ms | 10 / 15 ms |

The relative gap is much larger for `logreg`, because the model is tiny and most of PA's time goes on other work, such as handling the training data.

## 2. Load vs retrain (`2_load_vs_retrain.png`)

| Model, rows | Retrain | PA load | Result |
|---|---|---|---|
| logreg, 1,000 | 5 ms | 6 ms | Retraining was slightly faster |
| logreg, 5,000 | 12 ms | 10 ms | About the same |
| forest, 1,000 | 134 ms | 18 ms | Loading was about 7x faster |
| forest, 5,000 | 540 ms | 27 ms | Loading was about 20x faster |

Loading paid off clearly for the forest, but not for logistic regression at these sizes.

## 3. File size (`3_file_size.png`)

| Model, rows | PA database | joblib | joblib c3 |
|---|---|---|---|
| logreg, 1,000 | 168 KB | 2.4 KB | 1.8 KB |
| logreg, 5,000 | 791 KB | 2.4 KB | 1.8 KB |
| forest, 1,000 | 344 KB | 773 KB | 178 KB |
| forest, 5,000 | 1.19 MB | 1.53 MB | 404 KB |

PA stores a sample of the training data as well as the model. Its database was smaller than uncompressed joblib for the forest, but larger than compressed joblib in every case.

## 4. Lookup (`4_lookup.png`)

| Memories in database | PA lookup + load | joblib load |
|---|---|---|
| 1 | 5.8 ms | 0.6 ms |
| 10 | 7.5 ms | 0.6 ms |

PA finds the model from the data, while joblib is given the filename. Two points are too few to show how lookup time grows.

## Limits of these results

- `--quick` only covers 1,000 and 5,000 rows, up to 10 memories, and 2 repeats. Treat it as a smoke test, not a final benchmark.
- The comparison is about speed and size. PA also offers data matching and signed forest blobs, whose value these charts don't measure.

_________________________________________________________________________________________

### Other Matplotlib results using `--quick` cmd:

___________________________________________________________________________________________
1. _save_load results from PipelineAssembly vs joblib

<img width="800" height="530" alt="1_save_load" src="https://github.com/user-attachments/assets/44e42db3-a257-4da0-9605-8e782a578846" />

____________________________________________________________________________________________
2. _load_vs_retrain results from PipelineAssembly vs joblib

<img width="800" height="530" alt="2_load_vs_retrain" src="https://github.com/user-attachments/assets/2c6035b2-437e-4ea9-b504-faba547e4543" />

_____________________________________________________________________________________________
3. _file_size results from PipelineAssembly vs joblib
<img width="800" height="530" alt="3_file_size" src="https://github.com/user-attachments/assets/3b5c61d7-be30-4476-a3d8-3183552dd679" />


______________________________________________________________________________________________
4. _lookup results from PipelineAssembly vs joblib

<img width="800" height="530" alt="4_lookup" src="https://github.com/user-attachments/assets/eb694c52-7ec5-4a90-b325-d046bf24648d" />
