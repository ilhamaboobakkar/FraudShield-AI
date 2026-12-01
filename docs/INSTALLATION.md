# Windows installation and repository preparation

## Set up the environment

The working project was tested on **Windows with Python 3.13.1**. For a new installation, use a security-patched Python 3.13 build that supports the locked packages. The existing `.venv` is the simplest option for the college demo. [Runtime audit](../outputs/qa/security_audit.md)

Open PowerShell in the project root. This creates an environment only when `.venv` is absent.

```powershell
if (-not (Test-Path -LiteralPath '.venv')) {
    py -3.13 -m venv .venv
}
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython --version
```

If the existing environment cannot start, create and use `.venv-repro` to preserve it.

```powershell
if (-not (Test-Path -LiteralPath '.venv-repro')) {
    py -3.13 -m venv .venv-repro
}
$projectPython = '.\.venv-repro\Scripts\python.exe'
```

Install the recorded package versions only in a new environment. Use `pip check` in the working environment to check dependency consistency.

```powershell
& $projectPython -m pip install -r requirements-lock.txt
& $projectPython -m pip check
```

[`requirements.txt`](../requirements.txt) lists direct runtime, notebook, test, and benchmark dependencies. [`requirements-lock.txt`](../requirements-lock.txt) records the installed dependency versions for Windows and Python 3.13.1. It pins versions and leaves package sources and hashes unspecified. For a different platform or Python version, validate the package set and the saved pipeline before relying on it.

## Obtain the data and local artifacts

| File or directory | How to obtain it | Used for |
| --- | --- | --- |
| `data/creditcard.csv` | Download the original file from the Kaggle dataset page and extract it into `data/` | Dataset checks, split reconstruction, training, and evaluation |
| `models/best_model.joblib` and `models/model_metadata.json` | Copy the pair from a trusted working copy of FraudShield AI. To build a new pair locally, follow the reproduction steps below. | Single and batch scoring |
| `assets/demo_transactions.json` | Copy this matching file from an authorized local copy of the evaluated project | The three training examples and the downloadable batch demo |
| `outputs/eda/`, `outputs/training/`, and `outputs/evaluation/` | Use the saved aggregate reports and charts in the source checkout | Dashboard, Data Analytics, and Model Performance |
| `data/processed/` and the other model binaries | Run the reproduction steps in a separate local copy | Regenerating splits, candidate models, and held-out evaluation |

The demo asset is tied to the model checksum, threshold, and training split fingerprint. The original demo asset is suitable for the archived model pair. A different model or split requires a matching demo asset. Manual scoring works once the trusted model pair is present. The app reads report artifacts for its dashboards, so viewing them requires neither the full CSV nor a fresh fit. [Kaggle dataset source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Verify the copied model against its metadata before starting the app. For the archived model, the SHA-256 is also listed in the [model card](MODEL_CARD.md).

```powershell
$modelMetadata = Get-Content -LiteralPath 'models/model_metadata.json' -Raw | ConvertFrom-Json
$modelHash = (Get-FileHash -LiteralPath 'models/best_model.joblib' -Algorithm SHA256).Hash.ToLowerInvariant()
if ($modelHash -ne $modelMetadata.artifact_sha256) {
    throw 'The model does not match its metadata.'
}
& $projectPython -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://127.0.0.1:8501`. After dependencies and artifacts are available locally, scoring and saved reports work offline. Press `Ctrl+C` in the terminal to stop the server. [User guide](USER_GUIDE.md)

## Run checks and reproduce the analysis

The application and end-to-end tests use the matching local model, demo asset, and evaluation reports. Run the complete suite after placing the artifacts above.

```powershell
& $projectPython -m src.check_dataset
& $projectPython -m pytest -v
& $projectPython scripts/benchmark_app.py
```

Use a **separate working copy** for the following reconstruction. These commands write split files, train candidate models, and produce new reports. Keep the submitted evaluation artifacts as the record of the original run.

```powershell
& $projectPython -m src.check_dataset
& $projectPython -m src.preprocessing --clean
& $projectPython -m src.preprocessing --split
& $projectPython -m src.preprocessing --verify-splits
& $projectPython -m src.feature_preprocessing
& $projectPython -m src.eda --summary
& $projectPython -m src.eda --charts

& $projectPython -m src.train --model logistic --profile fast
& $projectPython -m src.train --model random_forest --profile fast
& $projectPython -m src.train --model smote --profile fast
& $projectPython -m src.train --tune --profile fast
& $projectPython -c 'from src.finalize import finalize_model; finalize_model()'

& $projectPython -m src.evaluate --test
& $projectPython -m src.evaluate --charts
```

`finalize_model()` verifies the validation evidence and writes the fitted pipeline and metadata. The separate call lets you generate the matching held-out reports before running integration tests that compare them. The `src.train --finalize` CLI additionally runs the project test suite and writes the Phase 4 audit. Use the archived model pair and demo asset for the original college demonstration results. A new fit is a separate run, even if its metrics agree.

## Repository preflight

At the 25 November 2026 preflight, the inspected workspace had no Git metadata. Tracked files and history could not be audited. The working-tree size scan outside environments and caches found one file above GitHub’s regular 100 MiB limit. GitHub issues a warning above 50 MiB. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

| File | Size | Repository treatment |
| --- | ---: | --- |
| `data/creditcard.csv` | 150,828,752 bytes (143.84 MiB) | Local only. Recipients obtain the file from Kaggle. |

The staging dry run used a temporary Git index. It listed **139** files, with `outputs/training/threshold_analysis.csv` the largest at **23.23 MiB**. The redacted scan found no common credential signatures in the candidate text files. The original workspace and its files stayed outside the staging operation.

The repository rules also keep processed data, serialized models, row-level predictions, raw demo examples, private uploads, and submission ZIP files local. The executed EDA notebook contains a raw row preview, so its source-only copy is provided in `notebooks/eda_source.ipynb`. The saved PNG scatter plot provides a fallback when the row-level interactive EDA HTML is absent. Git ignore rules apply to untracked files. Inspect any other checkout for files already in its index. [Git ignore behavior](https://git-scm.com/docs/gitignore)

On an existing checkout, start with `git status`. In this workspace, run the following initialization only when you are ready to create a local repository. It does not contact GitHub.

```powershell
git rev-parse --show-toplevel
# If the preceding command reports that this is not a Git repository
git init -b main
git status --short --branch
git check-ignore -v -- .env .env.local .streamlit/secrets.toml data/creditcard.csv models/best_model.joblib assets/demo_transactions.json
```

Preview the candidate files before staging. The path list allows standard Git ignore rules to exclude local artifacts.

```powershell
$projectPaths = @('.gitignore', '.env.example', '.streamlit/config.toml', 'README.md', 'requirements.txt', 'requirements-lock.txt', 'app.py', 'docs', 'src', 'ui', 'tests', 'scripts', 'assets', 'notebooks', 'models', 'outputs', 'screenshots', 'data/.gitkeep')
git add --dry-run -- $projectPaths
# Run the next line only after reviewing the dry-run list
git add -- $projectPaths
git diff --cached --name-only
git diff --cached --stat
git ls-files -- .env .env.local .streamlit/secrets.toml data/creditcard.csv models/best_model.joblib assets/demo_transactions.json
git grep --cached -I -l -E -e 'BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|(AKIA|ASIA)[A-Z0-9]{16}' -- .
```

The last command reports paths containing common credential patterns. Exit code 1 means it found no matches. Review any flagged paths before committing. The list of local-only files from `git ls-files` should be empty. If a real credential appears in a separate checkout, rotate it with its issuer before sharing that checkout.

For a local first commit after review, run `git commit -m "Prepare FraudShield AI academic project"`. If you choose to publish later, first create an empty repository under your own account and choose its visibility. For the new local repository’s `main` branch, replace the sample URL with that repository’s HTTPS URL. Use Git’s credential manager for authentication.

```powershell
$repositoryUrl = 'https://github.com/YOUR-ACCOUNT/YOUR-REPOSITORY.git'
git remote add origin $repositoryUrl
git push -u origin main
```
