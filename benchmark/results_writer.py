import pandas as pd
from pathlib import Path
import json

try:
    from openpyxl import load_workbook
    from openpyxl.styles import PatternFill, Font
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

    def add_result(self, metrics):
        self.results.append(metrics)

        for key in metrics.keys():
            if key not in self.fixed_columns:
                self.all_metric_columns.add(key)

    def add_iteration_data(self, dataset_name, iterations_list):
        self.iteration_data[dataset_name] = iterations_list

    def save(self):
        if not self.results:
            print("No results to save")
            return

        all_columns = self.fixed_columns + sorted(self.all_metric_columns)

        rows = []
        for result in self.results:
            row = {}
            for col in all_columns:
                if col in result:
                    value = result[col]
                    if value is None or value == "":
                        row[col] = "N/A"
                    else:
                        row[col] = value
                else:
                    row[col] = "N/A"
            rows.append(row)

        df = pd.DataFrame(rows, columns=all_columns)

        with pd.ExcelWriter(self.excel_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name="Summary")

            for dataset_name, iterations in self.iteration_data.items():
                if iterations:
                    iterations_df = self._create_iterations_dataframe(iterations)
                    iterations_df.to_excel(writer, index=False, sheet_name=dataset_name[:31])

        if OPENPYXL_AVAILABLE:
            self._apply_formatting()

        print(f"Results saved to: {self.excel_path}")

    def _create_iterations_dataframe(self, iterations_list):
        if not iterations_list:
            return pd.DataFrame()

        all_metric_keys = set()
        for iteration in iterations_list:
            metrics = iteration.get("metrics", {})
            all_metric_keys.update(metrics.keys())

        iteration_columns = ["iteration", "status", "timestamp"] + sorted(all_metric_keys)

        rows = []
        for iteration in iterations_list:
            row = {
                "iteration": iteration.get("iteration", "N/A"),
                "status": iteration.get("status", "N/A"),
                "timestamp": iteration.get("timestamp", "N/A")
            }

            metrics = iteration.get("metrics", {})
            for metric_key in all_metric_keys:
                row[metric_key] = metrics.get(metric_key, "N/A")

            rows.append(row)

        return pd.DataFrame(rows, columns=iteration_columns)

    def _apply_formatting(self):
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