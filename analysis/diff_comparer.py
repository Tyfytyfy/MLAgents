import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from mlagents.paths import AGENT_SOLUTIONS_DIR, AGENT_TABLES_DIR

import pandas as pd
from pathlib import Path
import json
import difflib
import shutil
from datetime import datetime
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font, Alignment
import os
from dotenv import load_dotenv

load_dotenv()


def find_latest_excel(results_dir=AGENT_TABLES_DIR):
    results_path = Path(results_dir)
    if not results_path.exists():
        return None

    excel_files = [f for f in results_path.glob("*.xlsx") if not f.name.startswith("~$")]
    if not excel_files:
        return None

    return max(excel_files, key=lambda x: x.stat().st_mtime)


def get_code_files(folder_path):
    folder = Path(folder_path)
    if not folder.exists():
        print(f"Folder does not exist: {folder_path}")
        return []

    code_files = sorted([f for f in folder.glob("code_*.py")],
                        key=lambda x: (int(x.stem.split('_')[1]), int(x.stem.split('_')[2])))

    print(f"Found {len(code_files)} code files in {folder_path}")
    for cf in code_files:
        print(f"  - {cf.name}")

    return code_files


def calculate_diff(file1, file2):
    with open(file1, 'r', encoding='utf-8') as f:
        lines1 = f.readlines()
    with open(file2, 'r', encoding='utf-8') as f:
        lines2 = f.readlines()

    diff = list(difflib.unified_diff(lines1, lines2, lineterm=''))
    return '\n'.join(diff)


def collect_all_diffs(folder_path):
    code_files = get_code_files(folder_path)

    if len(code_files) < 2:
        print(f"Not enough files to compare in {folder_path}")
        return None

    all_diffs = {}

    for i in range(len(code_files) - 1):
        file1 = code_files[i]
        file2 = code_files[i + 1]

        diff = calculate_diff(file1, file2)

        key = f"{file1.stem} -> {file2.stem}"
        all_diffs[key] = diff if diff.strip() else "No changes"
        print(f"  Diff {key}: {len(diff)} chars")

    final_code_path = code_files[-1]
    with open(final_code_path, 'r', encoding='utf-8') as f:
        final_code = f.read()

    return {
        "diffs": all_diffs,
        "final_code": final_code,
        "final_file": final_code_path.name
    }


def collect_individual_diffs(folder_path):
    code_files = get_code_files(folder_path)

    if len(code_files) < 1:
        return {}

    individual_diffs = {}

    for i in range(len(code_files)):
        if i == 0:
            with open(code_files[i], 'r', encoding='utf-8') as f:
                initial_code = f.read()

            iteration_num = int(code_files[i].stem.split('_')[1])
            individual_diffs[iteration_num] = {
                "from": None,
                "to": code_files[i].stem,
                "diff": None,
                "initial_code": initial_code
            }
        else:
            file1 = code_files[i - 1]
            file2 = code_files[i]

            diff = calculate_diff(file1, file2)

            iteration_num = int(file2.stem.split('_')[1])
            individual_diffs[iteration_num] = {
                "from": file1.stem,
                "to": file2.stem,
                "diff": diff if diff.strip() else "No changes",
                "initial_code": None
            }

    return individual_diffs


def generate_summary_with_openai(diffs_data):
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    diffs_text = ""
    for transition, diff in diffs_data["diffs"].items():
        diffs_text += f"\n=== {transition} ===\n{diff[:1000]}\n"

    prompt = f"""Analyze the evolution of this machine learning solution across multiple iterations.

All transitions and their diffs:
{diffs_text[:8000]}

Final solution:
{diffs_data["final_code"][:2000]}

Provide a concise summary (1-2 sentences) of the key evolution and changes across all iterations."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=200,
        temperature=0.3
    )

    return response.choices[0].message.content.strip()


def generate_initial_approach_description(code_text):
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    prompt = f"""Describe the initial machine learning approach used in this code in ONE SHORT SENTENCE (max 15 words).

Code:
{code_text[:3000]}

Respond with ONLY one very short sentence describing what was used (model, preprocessing, techniques)."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=50,
        temperature=0.3
    )

    return response.choices[0].message.content.strip()


def generate_single_change_description(diff_text, from_file, to_file):
    from openai import OpenAI

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    prompt = f"""Describe the key changes between {from_file} and {to_file} in ONE SHORT SENTENCE (max 10 words).

Diff:
{diff_text[:2000]}

Respond with ONLY one very short sentence describing what was modified."""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=50,
        temperature=0.3
    )

    return response.choices[0].message.content.strip()


def process_dataset(dataset_name, solutions_base=AGENT_SOLUTIONS_DIR, use_openai=True):
    folder_path = Path(solutions_base) / dataset_name

    diffs_data = collect_all_diffs(folder_path)

    if not diffs_data:
        return "No iterations to compare"

    try:
        if use_openai:
            summary = generate_summary_with_openai(diffs_data)
        else:
            summary = "OpenAI not configured"
    except Exception as e:
        summary = f"Error: {str(e)}"

    return summary


def process_individual_changes(dataset_name, solutions_base=AGENT_SOLUTIONS_DIR):
    folder_path = Path(solutions_base) / dataset_name
    individual_diffs = collect_individual_diffs(folder_path)

    change_descriptions = {}

    for iteration_num, diff_info in individual_diffs.items():
        try:
            if diff_info["initial_code"]:
                description = generate_initial_approach_description(diff_info["initial_code"])
                print(f"    Iteration {iteration_num} (initial): {description}")
            else:
                description = generate_single_change_description(
                    diff_info["diff"],
                    diff_info["from"],
                    diff_info["to"]
                )
                print(f"    Iteration {iteration_num}: {description}")

            change_descriptions[iteration_num] = description
        except Exception as e:
            change_descriptions[iteration_num] = f"Error: {str(e)}"

    return change_descriptions


def add_evolution_column_to_excel(excel_path, dataset_summaries):
    wb = load_workbook(excel_path)
    ws = wb["Summary"]

    header_row = [cell.value for cell in ws[1]]

    if "evolution" not in header_row:
        evolution_col = len(header_row) + 1
        ws.cell(1, evolution_col, "evolution")

        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        ws.cell(1, evolution_col).fill = header_fill
        ws.cell(1, evolution_col).font = header_font
    else:
        evolution_col = header_row.index("evolution") + 1

    dataset_col = header_row.index("dataset") + 1

    for row_idx in range(2, ws.max_row + 1):
        dataset_value = ws.cell(row_idx, dataset_col).value

        if dataset_value in dataset_summaries:
            ws.cell(row_idx, evolution_col, dataset_summaries[dataset_value])

    for column in ws.columns:
        max_length = 0
        column_letter = column[0].column_letter
        for cell in column:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(str(cell.value))
            except:
                pass
        adjusted_width = min(max_length + 2, 100)
        ws.column_dimensions[column_letter].width = adjusted_width

    wb.save(excel_path)


def add_change_descriptions_to_sheets(excel_path, all_change_descriptions):
    wb = load_workbook(excel_path)

    for dataset_name, change_descriptions in all_change_descriptions.items():
        sheet_name = dataset_name[:31]

        if sheet_name not in wb.sheetnames:
            print(f"  Sheet {sheet_name} not found, skipping...")
            continue

        ws = wb[sheet_name]
        header_row = [cell.value for cell in ws[1]]

        if "change_description" not in header_row:
            change_col = len(header_row) + 1
            ws.cell(1, change_col, "change_description")

            header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
            header_font = Font(bold=True, color="FFFFFF")
            ws.cell(1, change_col).fill = header_fill
            ws.cell(1, change_col).font = header_font
        else:
            change_col = header_row.index("change_description") + 1

        iteration_col = header_row.index("iteration") + 1

        for row_idx in range(2, ws.max_row + 1):
            iteration_value = ws.cell(row_idx, iteration_col).value

            if iteration_value in change_descriptions:
                ws.cell(row_idx, change_col, change_descriptions[iteration_value])

        for column in ws.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 100)
            ws.column_dimensions[column_letter].width = adjusted_width

    wb.save(excel_path)


def main():
    datasets = [f"circles_{i}" for i in range(100, 800, 100)]

    latest_excel = find_latest_excel()
    if not latest_excel:
        print("No Excel file found in results directory")
        return

    print(f"Found Excel: {latest_excel}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_excel = latest_excel.parent / f"{latest_excel.stem}_evolution_{timestamp}.xlsx"
    shutil.copy(latest_excel, backup_excel)
    print(f"Created backup: {backup_excel}")

    dataset_summaries = {}
    all_change_descriptions = {}

    use_openai = os.getenv("OPENAI_API_KEY") is not None

    for dataset in datasets:
        print(f"\nProcessing {dataset}...")

        summary = process_dataset(dataset, use_openai=use_openai)
        dataset_summaries[dataset] = summary
        print(f"  Overall summary: {summary}")

        print(f"  Processing individual changes...")
        change_descriptions = process_individual_changes(dataset)
        all_change_descriptions[dataset] = change_descriptions

    print(f"\nAdding evolution column to Summary sheet...")
    add_evolution_column_to_excel(backup_excel, dataset_summaries)

    print(f"\nAdding change descriptions to individual sheets...")
    add_change_descriptions_to_sheets(backup_excel, all_change_descriptions)

    print(f"\nDone! Updated Excel saved to: {backup_excel}")


if __name__ == "__main__":
    main()