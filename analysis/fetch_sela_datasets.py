"""Pobiera klasyfikacyjne zbiory z listy SELA (arXiv 2410.17238, Tabela 4) dostepne w OpenML."""
import sys, yaml, openml, pandas as pd
from pathlib import Path
SUITE = Path("data/suites/cc18")
SELA = {  # nazwa -> (openml id, metryka wg SELA)
    "credit-g": (31, "f1"), "Click_prediction_small": (42733, "f1"), "jasmine": (41143, "f1"),
    "kc1": (1067, "f1"), "kick": (41162, "f1"),
    "GesturePhaseSegmentationProcessed": (4538, "f1_weighted"),
    "mfeat-factors": (12, "f1_weighted"), "segment": (40984, "f1_weighted"),
    "wine-quality-white": (40498, "f1_weighted"),
}
for name, (did, metric) in SELA.items():
    dst = SUITE / name
    if (dst / "config.yaml").exists():
        print(f"{name}: juz jest"); continue
    try:
        d = openml.datasets.get_dataset(did, download_data=True)
        X, y, _, _ = d.get_data(target=d.default_target_attribute)
        df = X.copy(); df["target"] = y
        dst.mkdir(parents=True, exist_ok=True)
        df.to_csv(dst / f"{name}.csv", index=False)
        yaml.safe_dump({
            "dataset_name": name, "dataset_path": f"{name}.csv", "target_column": "target",
            "objective": (f"I want to classify {name} using stratified 10-fold cross-validation. "
                          f"Include recall, precision, f1, and auc-roc metrics."),
            "max_iterations": 10,
            "dataset_description": (d.description or "")[:4000],
            "source": {"repository": "OpenML", "dataset_id": did,
                       "benchmark": "SELA arXiv:2410.17238 Table 4", "sela_metric": metric},
        }, open(dst / "config.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
        print(f"{name}: {df.shape[0]} wierszy, {df.shape[1]-1} cech, {df['target'].nunique()} klas")
    except Exception as exc:
        print(f"{name}: BLAD {type(exc).__name__}: {str(exc)[:110]}")
