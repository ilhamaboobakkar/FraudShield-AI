# Deploy FraudShield AI on Streamlit Community Cloud

FraudShield AI serves the frozen class-weighted Random Forest pipeline and the Phase 5 held-out results. It runs in inference mode with the validation-selected cutoff `0.3386318023100041`.

## 1. Check the deployment files

Use the following case-sensitive paths from the repository root.

| Paths to include on the deployment branch | Used for |
| --- | --- |
| `app.py`, `.streamlit/config.toml`, `requirements.txt`, `src/`, `ui/` | Application entry point, runtime pins, and code |
| `models/best_model.joblib`, `models/model_metadata.json` | Trusted fitted pipeline and saved feature schema, cutoff, and model checksum |
| `assets/fraudshield-icon.png`, `assets/fraudshield.css`, `assets/demo_transactions.json` | Branding and three anonymized training examples for the single and batch demos |
| `outputs/eda/eda_statistics.json`, `outputs/eda/class_distribution.csv`, `outputs/eda/eda_findings.md`, `outputs/eda/charts/` | Dashboard counts and Data Analytics, including the sampled interactive scatter plot |
| `outputs/evaluation/test_metrics.json`, `outputs/evaluation/model_comparison.csv`, `outputs/evaluation/classification_report.csv`, `outputs/evaluation/evaluation_report.md`, `outputs/evaluation/charts/` | Official held-out comparison, report downloads, PNGs, and interactive curves |
| `outputs/training/random_forest_feature_importance.csv`, `outputs/training/random_forest_feature_importance.png` | Random Forest feature importance |

The app uses precomputed reports and can start and score without `data/creditcard.csv`, processed splits, candidate model binaries, or cached row-level test predictions. Keep those files, virtual environments, uploads, `.env`, and `.streamlit/secrets.toml` out of Git. Use a trusted model from this project. The app verifies its SHA-256 before loading it. Share the bundled training examples and sampled EDA chart only where the applicable dataset permissions allow. [Kaggle dataset source](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The model is **346,249 bytes** (338.13 KiB). It fits regular Git and GitHub’s browser upload limit. The raw dataset is **150,828,752 bytes** (143.84 MiB) and stays local. GitHub blocks files larger than 100 MiB in regular Git and limits browser uploads to 25 MiB. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

## 2. Verify locally on Windows

Run these commands from the project root using the working virtual environment. Use `requirements-lock.txt` to set up a separate development environment if you need the full test suite and notebooks.

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython --version
& $projectPython -m pip check
& $projectPython -m pytest -v

$metadata = Get-Content -Raw -LiteralPath 'models/model_metadata.json' | ConvertFrom-Json
$modelHash = (Get-FileHash -LiteralPath 'models/best_model.joblib' -Algorithm SHA256).Hash.ToLowerInvariant()
if ($modelHash -ne $metadata.artifact_sha256) { throw 'Restore the trusted model and matching metadata.' }

& $projectPython -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal. The working interpreter is **Python 3.13.1**. Community Cloud uses the Python **3.13** runtime selected during deployment. The root `requirements.txt` lists the pinned runtime dependency set, including the versions recorded when the pipeline was saved. [All runtime pins](requirements.txt) · [Model metadata](models/model_metadata.json)

| Package | Version |
| --- | --- |
| scikit-learn | 1.7.2 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| imbalanced-learn | 0.14.2 |
| pandas | 2.2.3 |
| joblib | 1.6.0 |
| threadpoolctl | 3.8.0 |
| Streamlit | 1.67.0 |
| Plotly | 6.9.0 |
| Pillow | 13.0.0 |
| PyArrow | 26.0.1 |

## 3. Review and push the deployment branch

Check the branch name, current changes, and existing remote. Preview the tracked changes and three existing deployment assets that become eligible for Git with this update.

```powershell
git status --short --branch
git branch --show-current
git remote
git ls-files -- .env .streamlit/secrets.toml data/creditcard.csv data/processed uploads outputs/evaluation/test_predictions.csv
git check-ignore -v -- .env .streamlit/secrets.toml data/creditcard.csv data/processed/example.joblib uploads/example.csv outputs/evaluation/test_predictions.csv

$deploymentChanges = @(
    '.gitignore', '.streamlit/config.toml', 'requirements.txt', 'README.md', 'STREAMLIT_DEPLOYMENT.md',
    'docs/INSTALLATION.md', 'docs/PROJECT_ARCHITECTURE.md', 'docs/USER_GUIDE.md', 'outputs/application/demo_guide.md',
    'ui/components.py', 'ui/views/batch.py', 'tests/test_security.py',
    'models/best_model.joblib', 'assets/demo_transactions.json', 'outputs/eda/charts/10_amount_vs_time_scatter.html'
)
git add --dry-run -- $deploymentChanges
```

The private-file `git ls-files` command should return no paths. Check that the rest of the runtime files listed in step 1 are already tracked. Review the staged list before committing and pushing to your GitHub repository.

```powershell
git add -- $deploymentChanges
git diff --cached --name-status
git commit -m "Prepare FraudShield AI for Streamlit Community Cloud"
git push -u origin HEAD
```

The current workspace uses remote `origin`. For a new repository, [connect its GitHub remote first](https://docs.github.com/en/get-started/git-basics/managing-remote-repositories).

## 4. Create the Community Cloud app

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with access to the GitHub repository. Select **Create app**, then **Yup, I have an app**.
2. Choose the GitHub repository and the branch you pushed. Set **Main file path** to `app.py`. Choose an available app URL if you want a custom subdomain.
3. Open **Advanced settings**, select **Python 3.13**, and leave **Secrets** empty. Select **Save**, then **Deploy**. Community Cloud installs the root `requirements.txt` and manages the server address and port. [Community Cloud deployment steps](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Dependency file rules](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
4. Review the app logs and open the assigned URL. Check the app’s sharing settings before sending the link to your evaluator. If you use a private app, grant the evaluator viewer access. [Community Cloud sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app)

## 5. Verify the hosted app

- On **Dashboard**, confirm that the model is available and the historical dataset total is **284,807**. On **Model Performance**, confirm the selected class-weighted Random Forest and the saved cutoff `0.3386318023100041`. Check the report and chart downloads.
- On **Single Transaction Prediction**, analyze the genuine, fraud, and near-cutoff examples. On **Batch CSV Analysis**, download the training demo CSV, upload it, and analyze all three rows. The bundled sample produces one flag.
- Open **Data Analytics** and **About Project**. Confirm the saved charts and demo guide appear.

If a model warning appears, check that both model files were committed on the deployed branch and that the SHA-256 matches. If dependency installation fails, check the selected Python version and the exact package named in the app logs. If a demo, chart, or report is missing, check the deployed branch for the exact filename and capitalization.

## Recover from a missing import on Community Cloud

For `ModuleNotFoundError: No module named 'plotly'`, confirm that the app is connected to this repository, branch `main`, and entry point `app.py`. Check that the app uses Python 3.13 and that the deployed branch has the root manifest with `plotly==6.9.0`. The development snapshot `requirements-lock.txt` stays separate. [Dependency file precedence](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

```powershell
git show HEAD:requirements.txt | Select-String '^plotly=='
git ls-remote origin refs/heads/main
```

From `main`, publish the verified dependency and documentation changes when ready.

```powershell
git add -- requirements.txt STREAMLIT_DEPLOYMENT.md
git diff --cached --name-status
git commit -m "Verify Streamlit Cloud runtime dependencies"
git push origin main
```

After pushing a manifest update, open **Manage app** and inspect the dependency installation log. Expect a successful install from `requirements.txt`. If the app continues to use an old environment, select **Reboot** from its menu and check the build log again. If the deployment was created with the wrong Python version, Community Cloud requires redeploying the app to select Python 3.13. [Reboot instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app) · [Change Python version](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python)

Community Cloud installs the manifest directly. The manifest was verified in a clean Linux Python 3.13 checkout with all six pages, the bundled single-transaction and batch demos, and the trusted saved model. Matplotlib and Seaborn are used to generate reports offline. The app serves the resulting files.

The model and static reports use Streamlit caches. Uploaded data is processed in memory on the hosted Streamlit server and kept in the uploader’s session. Use the bundled demo or other data authorized for cloud processing. For a reliable demonstration, use the three-row CSV and open the hosted URL before presenting.

## Local verification record

- Windows Python 3.13.1 passed all 179 automated tests. The four warnings came from Seaborn and Matplotlib in EDA chart tests.
- On Linux x86-64 in WSL, a clean Python 3.13.18 environment installed all 43 pinned runtime packages from wheels. The dependency check passed.
- On both platforms, a copy containing only the 70 runtime files returned HTTP 200 from Streamlit’s health endpoint. Streamlit AppTest rendered all six pages, scored all three single-transaction examples, and scored three batch rows with one flag. The copy had no `data/` directory.
- The selected pipeline and Phase 5 files matched the recorded artifact checksums. Hosted verification follows step 5 after you push and deploy.
