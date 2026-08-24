import pandas as pd
from pathlib import Path
import json

try:
    from openpyxl import load_workbook
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.utils.dataframe import dataframe_to_rows

    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    print("Warning: openpyxl not installed. Install with: pip install openpyxl")


class BenchmarkResultsWriter:

    def __init__(self, excel_path):
        self.excel_path = Path(excel_path)
        self.results = []
        self.all_metric_columns = set()
        self.iteration_data = {}

        self.fixed_columns = [
            "dataset",
            "objective",
            "status",
            "iterations",
            "execution_time",
            "total_tokens"
        ]

        self.reference_metric_keys = ["accuracy", "recall", "precision", "f1_score", "auc_roc"]

    def add_result(self, metrics):
        self.results.append(metrics)

        for key in metrics.keys():
            if key not in self.fixed_columns and not key.startswith("_"):
                self.all_metric_columns.add(key)

    def add_iteration_data(self, dataset_name, iterations_list):
        self.iteration_data[dataset_name] = iterations_list

    def save(self):
        if not self.results:
            print("No results to save")
            return

        print(f"\n=== SAVING EXCEL FILE ===")
        print(f"Path: {self.excel_path}")
        print(f"Results count: {len(self.results)}")

        metric_columns = sorted(self.all_metric_columns)
        print(f"Metric columns: {metric_columns}")

        rows = []
        for result in self.results:
            row = {}

            for col in self.fixed_columns:
                row[col] = result.get(col, "N/A")

            reference_metrics = result.get("_reference_metrics") or {}

            normalized_ref = {}
            for key, value in reference_metrics.items():
                if key == "auc_roc":
                    normalized_ref["roc_auc"] = value
                else:
                    normalized_ref[key] = value

            for metric in metric_columns:
                row[metric] = result.get(metric, "N/A")

                ref_key = f"ref_{metric}"
                ref_value = normalized_ref.get(metric, None)
                row[ref_key] = ref_value if ref_value is not None else "N/A"

            row["beat_accuracy"] = self._check_beat_benchmark(result.get("accuracy", "N/A"),
                                                              normalized_ref.get("accuracy"))
            row["beat_roc_auc"] = self._check_beat_benchmark(result.get("roc_auc", "N/A"),
                                                             normalized_ref.get("roc_auc"))

            if "error" in result:
                row["error"] = result["error"]

            rows.append(row)

        print(f"Created {len(rows)} rows")

        summary_columns = self.fixed_columns.copy()
        for metric in metric_columns:
            summary_columns.append(metric)
            summary_columns.append(f"ref_{metric}")
        summary_columns.extend(["beat_accuracy", "beat_roc_auc"])
        if any("error" in r for r in self.results):
            summary_columns.append("error")

        print(f"Summary columns: {len(summary_columns)}")

        df = pd.DataFrame(rows, columns=summary_columns)
        print(f"DataFrame shape: {df.shape}")

        try:
            print("Opening Excel writer...")
            with pd.ExcelWriter(self.excel_path, engine='openpyxl') as writer:
                print("Writing Summary sheet...")
                df.to_excel(writer, index=False, sheet_name="Summary")
                print("Summary sheet written")

                for dataset_name, iterations in self.iteration_data.items():
                    if iterations:
                        print(f"Writing {dataset_name} sheet...")
                        iterations_df = self._create_iterations_dataframe(iterations)
                        iterations_df.to_excel(writer, index=False, sheet_name=dataset_name[:31])
                        print(f"{dataset_name} sheet written")

            print(f"Excel file written successfully to {self.excel_path}")
        except Exception as e:
            print(f"ERROR writing Excel: {e}")
            import traceback
            traceback.print_exc()
            return

        if OPENPYXL_AVAILABLE:
            try:
                print("Applying formatting...")
                self._apply_formatting(metric_columns)
                print("Formatting applied successfully")
            except Exception as e:
                print(f"ERROR applying formatting: {e}")
                import traceback
                traceback.print_exc()

        print(f"Results saved to: {self.excel_path}")

    def _check_beat_benchmark(self, achieved, reference):
        if achieved == "N/A" or reference is None or reference == "N/A":
            return "N/A"

        try:
            a = float(achieved)
            r = float(reference)
            # Normalize to [0,1] — some metrics come as percentages (e.g. 80 instead of 0.80)
            if a > 1.0:
                a = a / 100.0
            if r > 1.0:
                r = r / 100.0
            return "Yes" if a > r else "No"
        except:
            return "N/A"

    def _calculate_delta_row(self, df, metric_columns):
        delta_row = {col: "" for col in df.columns}
        delta_row["dataset"] = "Δ (avg)"

        for metric in metric_columns:
            ref_col = f"ref_{metric}"

            if metric in df.columns and ref_col in df.columns:
                deltas = []
                for idx, row in df.iterrows():
                    if idx >= len(self.results):
                        break

                    achieved = row[metric]
                    reference = row[ref_col]

                    if achieved != "N/A" and reference != "N/A":
                        try:
                            a = float(achieved)
                            r = float(reference)
                            if a > 1.0: a = a / 100.0
                            if r > 1.0: r = r / 100.0
                            deltas.append(a - r)
                        except:
                            pass

                if deltas:
                    avg_delta = sum(deltas) / len(deltas)
                    delta_row[metric] = f"{avg_delta:+.3f}"
                else:
                    delta_row[metric] = "N/A"

        return pd.DataFrame([delta_row])

    def _calculate_beat_benchmark_row(self, df, metric_columns):
        beat_row = {col: "" for col in df.columns}
        beat_row["dataset"] = "Beat Benchmark"

        for metric in metric_columns:
            ref_col = f"ref_{metric}"

            if metric in df.columns and ref_col in df.columns:
                total = 0
                beat_count = 0

                for idx, row in df.iterrows():
                    if idx >= len(self.results):
                        break

                    achieved = row[metric]
                    reference = row[ref_col]

                    if achieved != "N/A" and reference != "N/A":
                        try:
                            a = float(achieved)
                            r = float(reference)
                            if a > 1.0: a = a / 100.0
                            if r > 1.0: r = r / 100.0
                            if a > r:
                                beat_count += 1
                            total += 1
                        except:
                            pass

                if total > 0:
                    beat_row[
                        metric] = f"Yes ({beat_count}/{total})" if beat_count > total / 2 else f"No ({beat_count}/{total})"
                else:
                    beat_row[metric] = "N/A"

        return pd.DataFrame([beat_row])

    def _create_iterations_dataframe(self, iterations_list):
        if not iterations_list:
            return pd.DataFrame()

        all_metric_keys = set()
        for iteration in iterations_list:
            metrics = iteration.get("metrics", {})
            for k in metrics.keys():
                if k != "folds":
                    all_metric_keys.update([k])

        sorted_metric_keys = sorted(all_metric_keys)
        iteration_columns = ["iteration", "status", "timestamp"] + sorted_metric_keys

        rows = []
        for iteration in iterations_list:
            iter_num = iteration.get("iteration", "N/A")
            metrics = iteration.get("metrics", {})

            # Mean row
            row = {
                "iteration": iter_num,
                "status": iteration.get("status", "N/A"),
                "timestamp": iteration.get("timestamp", "N/A")
            }
            for metric_key in sorted_metric_keys:
                row[metric_key] = metrics.get(metric_key, "N/A")
            rows.append(row)

            # Per-fold rows
            folds = metrics.get("folds", [])
            for fold_idx, fold_metrics in enumerate(folds, start=1):
                fold_row = {
                    "iteration": f"{iter_num}_fold_{fold_idx}",
                    "status": "-",
                    "timestamp": ""
                }
                for metric_key in sorted_metric_keys:
                    fold_row[metric_key] = fold_metrics.get(metric_key, "N/A")
                rows.append(fold_row)

        return pd.DataFrame(rows, columns=iteration_columns)

    def _apply_formatting(self, metric_columns):
        if not OPENPYXL_AVAILABLE:
            return

        wb = load_workbook(self.excel_path)

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]

            header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF")

            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font

            if sheet_name == "Summary":
                self._format_summary_sheet(ws, metric_columns)
            else:
                self._format_iteration_sheet(ws)

            for column in ws.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                ws.column_dimensions[column_letter].width = adjusted_width

            ws.freeze_panes = "A2"

        wb.save(self.excel_path)

    def _format_summary_sheet(self, ws, metric_columns):
        gray_fill = PatternFill(start_color="D3D3D3", end_color="D3D3D3", fill_type="solid")
        green_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
        yellow_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
        red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        beat_green = PatternFill(start_color="32CD32", end_color="32CD32", fill_type="solid")
        beat_red = PatternFill(start_color="DC143C", end_color="DC143C", fill_type="solid")
        beat_font_white = Font(bold=True, color="FFFFFF")

        for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
            for cell in row:
                value = cell.value
                col_letter = cell.column_letter
                header_cell = ws[f"{col_letter}1"]
                header_value = header_cell.value

                if header_value in ["beat_accuracy", "beat_roc_auc"]:
                    if value == "Yes":
                        cell.fill = beat_green
                        cell.font = beat_font_white
                    elif value == "No":
                        cell.fill = beat_red
                        cell.font = beat_font_white
                    elif value == "N/A":
                        cell.fill = gray_fill

                elif value == "N/A":
                    cell.fill = gray_fill

                elif isinstance(value, (int, float)) and cell.column > 6:
                    if value >= 0.8:
                        cell.fill = green_fill
                    elif value >= 0.6:
                        cell.fill = yellow_fill
                    elif value < 0.6:
                        cell.fill = red_fill

    def _format_iteration_sheet(self, ws):
        gray_fill = PatternFill(start_color="D3D3D3", end_color="D3D3D3", fill_type="solid")
        green_fill = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
        yellow_fill = PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid")
        red_fill = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        error_fill = PatternFill(start_color="FF0000", end_color="FF0000", fill_type="solid")
        error_font = Font(color="FFFFFF", bold=True)

        for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
            for cell in row:
                value = cell.value

                if value == "N/A":
                    cell.fill = gray_fill

                elif value == "ERROR" or value == "error":
                    cell.fill = error_fill
                    cell.font = error_font

                elif isinstance(value, (int, float)) and cell.column > 3:
                    if value >= 0.8:
                        cell.fill = green_fill
                    elif value >= 0.6:
                        cell.fill = yellow_fill
                    elif value < 0.6:
                        cell.fill = red_fill