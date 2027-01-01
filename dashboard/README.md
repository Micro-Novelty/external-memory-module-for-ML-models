# Memory Dashboard
 
A local web dashboard, with pixel-art and classic looks, for the model memories saved by `PipelineAssembly`.
 
## Features
 
- **Library:** browse, search and filter saved memories, with a star map that places similar training data close together.
- **Model pages:** settings, weights, stored samples, duplicate warnings, and drift checks.
- **Batch predictions:** predict a whole CSV, review the least confident rows first, name the classes, and download the results.
- **Try a prediction** and **test on new data** for models that can be rebuilt without unpickling.
- **Why didn’t my model load?** Ranks every candidate memory and compares your columns with the closest one.
- **Health check:** lists memories with problems.
- **Score history:** saved test results for each memory, with a trend per test file.
- **Load history:** every recorded `load_model` call, with status, chosen memory and similarity.
- **Compare:** two memories side by side, including scores on the same CSV.
- **Cleanup:** delete old memories (off by default).
 
## Requirements
 
- Python 3
- `numpy`, `pandas`, `scipy`, `scikit-learn`
- `AbstractIntegratedModule`, needed for the load checker, health check, similarity map, scoring and predictions
 
```bash
pip install numpy pandas scipy scikit-learn AbstractIntegratedModule
```
 
Load history needs a version of `AbstractIntegratedModule` that includes the `LoadHistory` class.
 
## Quick start
 
```bash
python memory_dashboard.py path/to/memories.db
```
 
Then open <http://127.0.0.1:8765>. Press Ctrl+C to stop.
 
If you pass only a file name to `init_db`, the library may store the database in `Documents/PipelineAssembly/`. Give the dashboard the full path. To find it:
 
```python
print(engine.get_database_path(engine.db_path))
```
 
## Options
 
| Option | What it does |
| --- | --- |
| `--port 9000` | Use another port (default 8765). |
| `--allow-delete` | Enable deleting on the Cleanup page. A backup is made first. |
| `--drift MEMORY_NAME file.csv` | Check new data for drift, print the result and exit. |
 
## Data drift
 
Upload recent inputs on a model’s page, or run it from a scheduler:
 
```bash
python memory_dashboard.py memories.db --drift MEMORY_NAME recent.csv
```
 
Replace `MEMORY_NAME` with the name shown on the library page. The CSV needs a header row and at least 30 rows.
 
Exit codes: `0` no drift, `1` drift found, `2` the check could not run. A missing memory name also exits with `1`, with a “No memory named” message.
 
Drift checks look at input columns one at a time. They do not measure accuracy.
 
## Load history
 
`load_model` calls are recorded automatically once you use a library version with `LoadHistory`. `save_model` calls are not recorded. Reload the History page to see new entries.
 
## Files written next to your database
 
| File | Contents |
| --- | --- |
| `<database>.history.db` | Load history (written by the library). |
| `<database>.drift.json` | Latest drift result for each memory. |
| `<database>.scores.json` | The newest 100 test results of each memory. |
 
## Security
 
- The server listens on `127.0.0.1` only and has no login. Do not expose it to a network.
- The dashboard never unpickles saved models, so forests and custom models cannot be scored or used for predictions.
- **Do not commit your data.** Databases hold samples of your training data, and the `.key` file is your signing key. Add these to `.gitignore`:
 
```gitignore
*.db
*.db-wal
*.db.key
*.drift.json
*.scores.json
*.backup-*
```
 
## Notes
 
The dashboard starts with the pixel look. Use the **Classic look** button in the navigation bar to switch to a non-pixel design, and **Pixel look** to switch back. Your browser remembers the choice.
 
The pixel fonts load from Google Fonts. Offline, the pixel look uses a monospace font instead.

 > **Found any bugs?** feel free to report it in issues!
