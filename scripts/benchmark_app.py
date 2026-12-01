"""Benchmark the local FraudShield dashboard, saved model, and batch workflow."""

import argparse
import json
import platform
import statistics
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _memory_mib() -> dict[str, float | None]:
    try:
        import psutil
    except ImportError:
        return {"rss": None, "peak_working_set": None}
    usage = psutil.Process().memory_info()
    peak = getattr(usage, "peak_wset", None)
    return {"rss": round(usage.rss / 1024**2, 2),
            "peak_working_set": round(peak / 1024**2, 2) if peak is not None else None}


def _statistics(samples: list[float]) -> dict:
    return {"runs": len(samples), "median_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3), "max_ms": round(max(samples), 3),
            "samples_ms": [round(value, 3) for value in samples]}


def _time_calls(operation, repetitions: int) -> dict:
    samples = []
    for _ in range(repetitions):
        start = perf_counter()
        operation()
        samples.append((perf_counter() - start) * 1000)
    return _statistics(samples)


def _dashboard_worker() -> dict:
    start = perf_counter()
    from streamlit.testing.v1 import AppTest

    dashboard = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    elapsed = (perf_counter() - start) * 1000
    if dashboard.exception or not any("<h1>FraudShield AI</h1>" in node.proto.body for node in dashboard.get("html")):
        raise RuntimeError("The dashboard did not render successfully in AppTest.")
    return {"first_render_ms": elapsed, "memory_mib": _memory_mib()}


def _run_dashboard(repetitions: int) -> dict:
    records = []
    for _ in range(repetitions):
        result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--dashboard-worker"],
                                cwd=ROOT, capture_output=True, text=True, timeout=60, check=True)
        records.append(json.loads(result.stdout))
    return {"timing": _statistics([row["first_render_ms"] for row in records]),
            "memory_mib_per_process": [row["memory_mib"] for row in records]}


def _workload(repetitions: int, cold_loads: int) -> dict:
    import pandas as pd

    from ui import data_loader as loader
    from ui.batch_data import read_batch_csv, spreadsheet_csv
    from ui.views.batch import _score_batch

    cold_times = []
    for _ in range(cold_loads):
        loader._cached_predictor.clear()
        loader._read_report_file.clear()
        loader._json_report.clear()
        start = perf_counter()
        model = loader.load_model()
        cold_times.append((perf_counter() - start) * 1000)
    load_memory = _memory_mib()
    order = model.metadata["feature_names"]
    demos = loader.load_demo_transactions(model.metadata)
    reference = {demo.id: model.predictor.predict_one(demo.features) for demo in demos}
    warm_model = _time_calls(loader.load_model, repetitions)
    single = _time_calls(lambda: model.predictor.predict_one(demos[2].features), repetitions)

    def read_reports() -> None:
        loader.load_json_report(loader.EDA_DIR / "eda_statistics.json")
        loader.load_csv_report(loader.EVALUATION_DIR / "model_comparison.csv")

    read_reports()
    static_reports = _time_calls(read_reports, repetitions)
    batches = {}
    for count in (100, 1000):
        selected = [demos[index % len(demos)] for index in range(count)]
        frame = pd.DataFrame([demo.features for demo in selected], columns=order)
        upload = frame.assign(source_row_id=[str(demo.source_row_id) for demo in selected],
                              Class=[demo.source_label for demo in selected])
        payload = spreadsheet_csv(upload)

        def parse():
            return read_batch_csv(payload, order, max_bytes=50 * 1024**2)

        parsed = parse()
        result = _score_batch(parsed, model)
        decisions = result.table["predicted_class"].tolist()
        if decisions != [reference[demo.id]["predicted_class"] for demo in selected]:
            raise RuntimeError("Single and batch classifications disagree on the bundled examples.")
        scores = result.table["fraud_score"].tolist()
        if any(abs(score - reference[demo.id]["fraud_score"]) > 1e-14 for score, demo in zip(scores, selected, strict=True)):
            raise RuntimeError("Single and batch scores disagree on the bundled examples.")

        def process():
            return _score_batch(parse(), model)

        batches[str(count)] = {
            "upload_sha256": sha256(payload).hexdigest(), "rows": count,
            "inference": _time_calls(lambda: model.predictor.predict_batch(parsed.features), repetitions),
            "parse_score_and_build_downloads": _time_calls(process, repetitions),
            "decision_sha256": sha256(bytes(decisions)).hexdigest(),
            "scores_rounded_to_12_dp_sha256": sha256(json.dumps([round(score, 12) for score in scores]).encode()).hexdigest(),
            "retained_result_bytes": int(result.table.memory_usage(deep=True).sum()) + len(result.all_csv) + len(result.flagged_csv),
            "csv_output_bytes": len(result.all_csv) + len(result.flagged_csv),
        }

    return {
        "model_sha256": model.metadata["artifact_sha256"], "threshold": model.predictor.threshold,
        "cold_model_load": _statistics(cold_times), "warm_model_load": warm_model,
        "warm_static_report_pair": static_reports, "single_inference": single,
        "example_scores": reference, "batches": batches,
        "memory_mib": {"after_cold_model_load": load_memory, "after_benchmark": _memory_mib()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=21, help="Runs for each warm measurement")
    parser.add_argument("--cold-runs", type=int, default=3, help="Runs for the dashboard and cold model load")
    parser.add_argument("--dashboard-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dashboard_worker:
        print(json.dumps(_dashboard_worker()))
        return
    if min(args.repetitions, args.cold_runs) < 1:
        parser.error("Run counts must be positive.")

    startup = _run_dashboard(args.cold_runs)
    report = {
        "environment": {"os": platform.system(), "python": platform.python_version(),
                        "streamlit": version("streamlit"), "scikit_learn": version("scikit-learn"), "pandas": version("pandas")},
        "inputs": "Bundled genuine, fraud and near-cutoff training examples repeated deterministically for batch timing.",
        "dashboard_startup": startup,
        **_workload(args.repetitions, args.cold_runs),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
