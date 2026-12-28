# [=] AbstractIntegratedModule 

**Custom made specialized Python framework that provide external memory module for Scikit-learn models and optimizedd Deep learning models with built in external memory.**
_________________________________________________________________________________________________

<img width="800" height="400" alt="Energy_Consumption_Training py - Desktop - Visual Studio Code 18_10_2026 12_57_26" src="https://github.com/user-attachments/assets/a9ea0b41-3761-4302-bccb-a3228dd77fd3" />

[![PyPI Downloads](https://static.pepy.tech/personalized-badge/abstractintegratedmodule?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/abstractintegratedmodule)
[![PyPI version](https://img.shields.io/pypi/v/AbstractIntegratedModule.svg)](https://pypi.org/project/AbstractIntegratedModule/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10|3.11|3.12|3.13](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20ARM64-lightgrey)](#)
[![CI](https://img.shields.io/github/actions/workflow/status/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/cibuildwheel.yml?branch=main)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/actions)
[![GitHub stars](https://img.shields.io/github/stars/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models?style=social)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/commits)
_________________________________________________________________________________________________

## Intro:
AbstractIntegratedModule or short as *AIM* is Python machine learning framework that **provides an external memory for python scikit-learn library and regular ML Models (MLP, Transformer) that is already backed by *external memory* from SQLite Database to store weights as memory, each memory inside the Model is auditable, transparent, and allows user to create a different memory for the Model to learn new things, without overwriting the *previous saved, trained weights* inside the SQlite Database from different tasks**. Users can firstly train the model, and load the required weights for that specific memory name for later usage, train the current Model with another task while preserving the previous trained weights as memory inside the SQlite Database.

> [!IMPORTANT]
> This framework does not provide a standalone, new novel Deep-learning algorithms for a near-perfect continual learning behavior model, it is a Python framework that utilized SQlite database as a way to save memory and provide an instruction to build a stateful continual learning memory augmented Machine learning model.
> The provided capability of continual learning does not provides the Model with "greater accuracy" than baseline Models, this framework is intented to provide consistent accuracies for Machine learning Models using external memory (SQlite database) across different tasks while continuously training using the provided samples.
>
> NOTE:
> 
> The framework provides 2 main modules, PipelineAssembly for creating external memory for scikit-learn models, and IntegratedPipeline for regular built-in models inside the framework that is already augmented with external database (see intro below).
> - This Framework requires a machine that supports Python with RAM above > 2 GB and free memory storage > 8 GB for faster continuous training on classification tasks (Does not work or perform worse in smaller more constrained Single Board Computers with lower RAM <256 MB and memory storage < 2 GB), works stable accross ARM and x86-64 architectures.
> - This Framework is made to be used for local tasks where fast continuous training can be made as a background backend process, assuming user has time to wait for training to be completed and NOT intended to be used for tasks requiring very fast decision making (in milisencond range).
> - Continuous Training requires higher RAM usage for regression tasks (Consider to batch samples to smaller samples, and feed to the Model one after another to form smaller memories).
> - All of the files provided here can be found in the main Github repository, for users who read the README in PyPi, and wanted to try out the provided Python, shell or Dockerfile scripts for tests and demo, consider visiting the official github repository:
> - link: https://github.com/Micro-Novelty/IntegratedPipeline-Specialized-Non-LLM-AI-Agent-Framework
>
> *Consider check:*
> - [MANN introduction, proofs and demo scripts](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/tree/introduction)


[![Open Issues](https://img.shields.io/github/issues-raw/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models?label=Open%20Issues)](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/issues)
![Security](https://img.shields.io/badge/security-scanned-green.svg)


____________________________________________________________________________________________________________________
## Library Short Description
- Development Stage on PyPi: [![PyPI version](https://img.shields.io/pypi/v/AbstractIntegratedModule.svg)](https://pypi.org/project/AbstractIntegratedModule/) Official Stable Release.
- Author and Maintainer: Micro-Novelty and EpsitronNet-bot.
- library Source-Code is Open-sourced with MIT License.
- Main purpose: Provide an external memory module for scikit-learn models.
  - Experimental: Provide a framework to build Deep learning models optimized using Cython + PipelineAssembly style external memory already augmented for Transformer and LSTM.
    
- Installation: 
  ```bash
  pip install AbstractIntegratedModule
  python -m pip install AbstractIntegratedModule
  python3 -m pip install AbstractIntegratedModule
  ```

### Github Link (for Visiting and cloning)
> - https://github.com/Micro-Novelty/IntegratedPipeline-Specialized-Non-LLM-AI-Agent-Framework

- The library published in PyPi includes precompiled binaries (Python wheels) for:
 - aarch64 manylinux_2_17+ architecture -> Python version 3.10, 3.11 only.
 - aarch64 musllinux_1.2+ architecture -> Python version 3.10, 3.11 only.
 - Windows 64 bit architecture (Python 3.10, 3.11, 3.12.
 - single tarball file for broad compatibilty accross different Architectures and versions compatible up to Python version 3.14.
 - Note:
   - For Linux x86-64 and Mac-OS Python Wheels can be downloaded using pip steps below.
 ____________________________________________________________________________________________________
- Library installation if you don't have aarch64 setup, you can download the correct wheel for your setup in this repository or by using pip:
  - ✨ use pip for downloading the correct wheels for your setup:
     - ```bash
       pip install abstractintegratedmodule --extra-index-url https://Micro-Novelty.github.io/abstract-modules/whl/ --break-system-packages
       # ensures proper installation by bypassing pip strict external download setup. 
       ```
       - Note: Using the above installation --extra-index method provides Python Wheels for:
       - x86_64 and aarch64 with manylinux (v. 2.17+) and musllinux (v. 1.2+) architecture.
       - macOS with aarch64 and x86_64 architecture. (v. 10.9+)
       - All of this Wheels provided in the Repository Only Provides Wheels for python with version 3.10 3.11 and 3.12.
       - This setup will automatically download the correct wheel Based on your python/pip version and OS / hardware architecture setup.

- For specific module in Rust for handling and loading Weights and Parsing JSON values with reduced memory lookup overhead.
 - Consider using this Optimization library by using:
    - ```bash
      pip install abstract-weights-core
      ```
    - Note: This Optimization would help AbstractIntegratedModule IntegratedPipeline module with faster JSON parsing and much more flexible database handling handled efficiently using Rust programming language.


   
__________________________________________________________________________________________________

## PipelineAssembly intro:
- PipelineAssembly is a helper module **specifically designed for providing a way to build regular scikit-learn (sklearn) Pipelines that contains sklearn models (MLP, LinearRegression,  RandomForest) where each Model parameters and weights inside the regular Pipeline is already registered to be saved into an external memory (SQLite database)**. In short, this module is a gateway to connect to the SQLite database to form stateful continual learning behavior specifically designed for sklearn models.

- Benefits:
  - Saving model parameters and arguments are cheap without quickly accumulate as storage bloat as it was converted to binary (BLOB) inside the SQLite database and JSON for simpler parameter arguments.
  - Model parameters retrieval only requires user to only pass the X, y samples and the model used, as arguments to the save_to_database() function, no constant memory strings to remember load saved parameters and weights. This provides user flexibility allowing them to continuously train their single model on other samples without creating its own specific memory name strings for each saved Model parameters.

## Architectural flow:
<img width="800" height="500" alt="Alur PipelineAssembly Empat Langkah" src="https://github.com/user-attachments/assets/0d9e1f7e-6736-40f6-ace0-69b6d876863c" />


________________________________________________________________________________________________

## Requirements

### Environment & Data Requirements

| Requirement | Specification |
| :--- | :--- |
| **Python** | `v3.11 – 3.14` |
| **Scikit-learn** | `>= 1.5` |
| **Input Data** | Classification, regression, or anomaly detection samples |

### Supported Scikit-learn Models

| Task Type | Supported Models |
| :--- | :--- |
| **Classification** | `MLPClassifier`, `RandomForestClassifier`, `LogisticRegression`, `SGDClassifier` |
| **Regression** | `LinearRegression`, `Ridge`, `SGDRegressor`, `TransformedTargetRegressor` (with `Ridge` or `SGDRegressor`) |
| **Anomaly Detection** | `IsolationForest` |

> **Note:** Scikit-learn models not listed above are currently unsupported for `




_______________________________________________________________________________________________

### Quick usage:
- Example using single MLP model (for other models, see NOTE below)
```python
# ____________ imports  _____________
from sklearn.neural_network import MLPClassifier
from AbstractIntegratedModule import PipelineAssembly
from sklearn.model_selection import train_test_split

X, y = "All your samples here"
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )  # split the data (important).


# _____________ init _______________
# put all your mlp hyperparams you will use for training and prediction inside this (defaults) dictionary:
defaults = dict(max_iter=1000, alpha=1e-3, early_stopping=False, n_iter_no_change=20) 
# defaults dict are NOT needed for other models except MLP (remove defaults dict when using other models).

# initialize PipelineAssembly:
mod = PipelineAssembly(mlp_defaults=defaults)
model_name = "mlp" # "mlp" name is freely customizable, can be change to any name (Must be str).

# register to PipelineAssembly, pass only the Model name (instance) and model_name:
mod.register(MLPClassifier, model_name) 

# database setup:
db_path = "memory_storage.db" # path to your sqlite database.
conn = mod.init_db(db_path) # create the database and connections, pass db_path as argument.

mod.list_memories(conn) 
# utility function to list memories inside the database, pass conn as argument.

# ___________________ model setup ____________________________________
# put the MLP and its params here:
MODEL = {model_name: lambda: MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=1000,
                                 early_stopping=False, n_iter_no_change=20, random_state=42, verbose=True)
        } 
# NOTE:
# using this dictionary setup is a must to let PipelineAssembly do a correct model retrieval. (User can change MLPClassifier into other models the user want)
# define MLP instance and its hyperparams inside MODEL Dict, Note that the params, hyperparams and arguments used in the MLP class have the same similarity as in the previous (defaults) dictionary.
# MODEL can store many MLP class more than 1 inside the dictionary, allowing users to save as many models as possible.
# for example here we only use 1 MLP Model.
# ex: 5 separate MLP class, requires 5 separate model_name strings you need to create, and pass all the MLP classes into the MODEL dictionary with its respective model_name string for each MLP model.
# ex with other Models:
# MODEL = {model_name: lambda: LinearRegression()} 

# choose the model based on model_name string.
chosen_model = MODEL[model_name]()  # <- pass with extra ().


# ________________________ Model parameters and weights retrieval ________________________
# like= parameter is used to load the model instance saved in database.
saved_model, saved_imputer, saved_scaler = mod.load_model(X, y, like=chosen_model)

# if saved_model is not None, the imputer and scaler is guaranteed to exist.
if saved_model is not None:
    # This function assembles a new Pipeline with the saved model parameters and weights.
    pipeline = mod.build_pipeline(saved_model, saved_imputer, saved_scaler)   
    # preprocess with the loaded imputer and scaler (IMPORTANT FUNCTION) after build_pipeline().
    mod.update(pipeline, X_train, y_train)

else:
    # Build entirely new Pipeline() class with the Model you want
    pipeline = mod.new_pipeline(chosen_model)
    pipeline.fit(X_train, y_train)

# user can initiate fine tuning before saving the model.

# ____________________________ Save Model parameters __________________________
# only save if saved_model is fully None.
if saved_model is None:
    # pass conn, samples, and your pipeline:
    mod.save_model(conn, X, y, pipeline)
else:
    # skip saving the model parameters if previous model parameters are loaded.
    print('[>] Saved model loaded, saving model is not needed')

```

- NOTE: See in depth explanations and other usage examples using PipelineAssembly with other Models (RandomForest, LogisticRegression, etc):
  - path: [pipeline_assembly_documentation.md](split-READMEs/pipeline_assembly.md)


__________________________________________________________________________________________________________

### Troubleshooting `PipelineAssembly`

**Check this first**

```python
pa = PipelineAssembly()
pa.init_db("memories.db").close()                 # 1. set the database
pa.register(IsolationForest, "isolation_forest")  # 2. register, once per instance
pipe = pa.new_pipeline(IsolationForest(random_state=1)).fit(X)  # 3. fit
pa.save_model(X=X, model=pipe)                    # 4. keywords, not positions

model, imputer, scaler = pa.load_model(x=X, like=IsolationForest)
if model is None:
    print(pa.last_status, pa.last_error)          # why it failed
else:
    pipe = pa.build_pipeline(model, imputer, scaler)
```

`y` is needed for every model except anomaly models.

### `load_model` returns `(None, None, None)`

| `last_status` | Meaning | Fix |
|---|---|---|
| `no_memory` | No memory with this model type and column count | Check the database path, the registered key and the number of columns in `x` and `y` |
| `no_exact_match` | The data differs from what was saved, even if it prints 100.0% similarity | Pass the same data, or `require_exact=False` to accept similar data |
| `below_threshold` | Best similarity is under `threshold` (default 0.9) | Save a memory for this data, or lower `threshold` deliberately |
| `version_mismatch` | A forest was saved under another scikit-learn version | Refit and re-save, or `allow_version_mismatch=True` |
| `untrusted_blob` | A forest's signature could not be verified | See "Signing key" below |
| `invalid_data` | `inf`, or NaN that median imputation could not fill | Clean the data, including all-NaN columns |
| `restore_failed` | Rebuilding the model failed | Read `last_error`, or pass `strict=True` for the traceback |

`threshold` only matters with `require_exact=False`. `strict=True` raises for `invalid_data`, `untrusted_blob` and restore exceptions, not for a missing or mismatched memory.

Always test `model is None`. `build_pipeline(None)` does not raise; it returns a broken pipeline that fails later.

### Errors when setting up

| Message contains | Cause | Fix |
|---|---|---|
| `is not registered` | `register` was not called on this instance | Register the exact class; subclasses don't inherit a registration |
| `already registered` | `register` ran twice | Register once, e.g. don't rerun only that notebook cell |
| `Unknown model class` | No built-in support | Pass `dump=`, `restore=` and `update=` |
| `LogisticRegressionCV cannot be stored` | No single `C` | Fit `LogisticRegression` with the chosen `C` |
| `has no 'params' column` | The database has an older or different table layout | Point `init_db` at a new file |

A relative database path is resolved from the folder of the module file, not your working directory. Check it with `pa.get_database_path("memories.db")`.

### Errors in `save_model`

| Message contains | Cause | Fix |
|---|---|---|
| `Path to database is missing` | `init_db` not called | Call `init_db` first |
| `Imputer or scaler might be None` | Actually means `model` is `None`. Often caused by `save_model(X, y, pipe)`, where `X` is read as `conn` | Use `save_model(X=X, Y=y, model=pipe)` |
| `Some samples are None` | `X` or `Y` is missing | Pass both (`Y` is optional for anomaly models) |
| `store the imputer and scaler` | A bare model was passed | Pass a fitted pipeline from `new_pipeline` |
| `steps this memory cannot store` | Extra pipeline step, such as PCA | Keep imputer, scaler or one `ColumnTransformer`, then the model |
| `scales BEFORE it imputes` | Wrong step order | Put `SimpleImputer` first |
| `only SimpleImputer(...)` / `only a default StandardScaler` | Non-default preprocessing | Use `median` imputation and a default scaler |
| `cannot save a memory` | `inf` or unfillable NaN | Clean the data |
| sklearn's `NotFittedError` | The pipeline was not fitted | Call `fit` first |

For categorical columns, use `new_pipeline(model, X=df, categorical=[...])`. On load, the DataFrame must have the same input columns in the same order, or you get `expects the DataFrame columns`.

### Errors in `update`

| Symptom | Cause | Fix |
|---|---|---|
| `object has no attribute 'steps'` | A bare model was passed | Pass the pipeline |
| `labels the model has never seen` | New class in the batch | Retrain from scratch with all classes |
| `has no samples of` | A known class is missing (SGD is exempt) | Include every class in the batch |
| Warning: `REFITS it on the new data` | Linear, Ridge and LogisticRegression can't learn incrementally | Pass `replay=(X_old, y_old)`, or `forget_ok=True` |
| `update needs at least N rows` | IsolationForest batch smaller than `max_samples_` | Use a bigger batch |
| `the model expects N features` | Column count changed | Match the training columns |
| `not growing` | Forest reached `max_trees` (1000) | Raise `max_trees` or retrain |

`update` changes the model in memory only. Call `save_model` to keep it.

### Signing key (forest models)

Forests are saved as signed pickles. The key comes from `blob_key=`, then the `MODEL_MEMORY_KEY` environment variable, then `<database>.key`.

- Move the `.key` file together with the database, and never share or commit it.
- A signature mismatch means the record changed or a different key is in use. Restore the right key, or refit and re-save.
- `trust_blobs=True` skips verification. Use it only if you fully trust the database, because loading a pickle can run code.

### Results look wrong

- **Anomaly flags shifted after `update`:** with a numeric `contamination`, the cut-off is recalculated from the new batch only.
- **Similar data loaded the wrong model:** check `pa.last_match`, and keep `require_exact=True`.
- **A setting changed after reload:** see `unsaved_params_docs.md`.
- **Memory missing or unexpected:** run `pa.list_memories()`.



_______________________________________________________________________________________________________________

### Consider check
  - [IntegratedPipeline module](https://github.com/Micro-Novelty/framework-for-stateful-continual-learning-machine-learnig-models/tree/integrated-pipeline-branches)
  - [ROADMAP.md](ROADMAP.md)
  - [SECURITY.md](SECURITY.md)
  - [Contributing.md](Contributing.md)
  - [changelog.md](changelog.md)
  - [requirements-For-Contributors](utility_setups/dev_needs.txt) for contributors requirements.
  - Separated README contents for better understanding: [split-READMEs](split-READMEs)
  > - Introduction to MANN Models, Transformer and LSTM,
  > - Proofs of library performance,
  > - Video documentation and P2P demo,
  > - Alpha based documentation for Transformer,
  > - Main Architectures for the entire library,
  > - Branch: [introduction, proofs and demo scripts](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/tree/introduction)
  - > Library Python wheels provider repository: [Wheels provider repository)](https://github.com/Micro-Novelty/abstract-modules/releases)

**Consider check our other project**

> - Claude code skill specifically for creating a Pytorch Model (MLP, Transformer, LSTM all in pytorch) that mimics AbstractIntegratedModule memory management system that Continuously learn:
>  - Branch: [View Create continual learning pytorch model skill for claude Code](https://github.com/Micro-Novelty/IntegratedPipeline-Framework-for-Continual-learning-Machine-Learning-Models/tree/create-clm-model)
>  - Framework stress test: [View github actions for framework stress tests](https://github.com/Micro-Novelty/abstract-modules/actions)
>    - The stress test includes testing the framework using Github ARM64 and x86-64 runners. (Mac-OS runners might have issues).
>    - Check out any jobs that has "Test wheels" that's where the framework is tested against Regular samples, P2P and asynchronous processing capabilities.
>    - The asynchronous test might fail due to Github strict resource constraints, environment limits, and silent process terminations.
  

### Source code
- Note: The source code is provided in the repository *src* folder.
- [=] Full Monolithic extensively-documented source code (12K+ Lines): [AbstractIntegratedModule.py](src/AbstractIntegratedModule.py)
- [=] Separated Modules of AbstractIntegratedModule With proper Documentation: [separated_module](separated_module) (Note: it may be outdated).
- [=] up-to-date Source code: [AbstractIntegratedModule.pyx](src/AbstractIntegratedModule.pyx) and [AbstractOptimizedModules.pyx](src/AbstractOptimizedModules.pyx) files for independent compilation or direct compiling on real ARM64 device or if you want to see the up-to-date, undocumented version of AbstractIntegratedModule library.
- [lib.rs](rust_optimization_setups/lib.rs) that contains Rust optimization for Models weight handling for IntegratedPipeline.
> - [~] Note:
>   - The source code is open and Free to anyone who:
>   - Use it: Run the software for any personal, academic, or commercial purpose.
>   - Modify it: Change the source code to fit their needs.
>   - Distribute it: Share the original or modified code with others.
>   - Commercialize it: Package, brand, and sell the software for profit.


### License
[>] LICENSE: - MIT (2026) || See [LICENSE](LICENSE) for more information.








