import os
import difflib
import re
from fpdf import FPDF

# Konfiguracja
SOLUTIONS_DIR = "/mnt/e/MLAgents/examples/heart_big/generated_solutions"
REPORT_FILENAME = "code_changes_report.pdf"


class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, 'ML Pipeline Evolution Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, num, label):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 10, f'Change: Iteration {num} -> {num + 1}', 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Courier', '', 10)

        for line in body.split('\n'):
            if line.startswith('+'):
                self.set_text_color(0, 100, 0)
                if line.startswith('+++'):
                    self.set_text_color(0, 0, 0)
            elif line.startswith('-'):
                self.set_text_color(180, 0, 0)
                if line.startswith('---'):
                    self.set_text_color(0, 0, 0)
            elif line.startswith('@'):
                self.set_text_color(0, 0, 255)
            else:
                self.set_text_color(80, 80, 80)

            line = line.encode('latin-1', 'replace').decode('latin-1')
            self.multi_cell(0, 5, line)

        self.ln()
        self.set_text_color(0, 0, 0)


def get_iteration_number(filename):
    match = re.search(r'code_(\d+)\.py', filename)
    return int(match.group(1)) if match else -1


def generate_diffs():
    if not os.path.exists(SOLUTIONS_DIR):
        print(f"Directory {SOLUTIONS_DIR} does not exist!")
        return

    files = [f for f in os.listdir(SOLUTIONS_DIR) if f.startswith("code_") and f.endswith(".py")]
    files.sort(key=get_iteration_number)

    if len(files) < 2:
        print("Not enough files to compare (need at least 2).")
        return

    pdf = PDF()
    pdf.add_page()

    print(f"Found {len(files)} files. Generating report...")

    for i in range(len(files) - 1):
        file_a = files[i]
        file_b = files[i + 1]

        path_a = os.path.join(SOLUTIONS_DIR, file_a)
        path_b = os.path.join(SOLUTIONS_DIR, file_b)

        with open(path_a, 'r', encoding='utf-8') as f1, open(path_b, 'r', encoding='utf-8') as f2:
            lines_a = f1.readlines()
            lines_b = f2.readlines()

        diff = difflib.unified_diff(
            lines_a, lines_b,
            fromfile=file_a,
            tofile=file_b,
            lineterm='',
            n=2
        )

        diff_text = '\n'.join(list(diff))

        if not diff_text.strip():
            diff_text = "(No changes in code structure)"

        pdf.chapter_title(i, "")
        pdf.chapter_body(diff_text)

    try:
        pdf.output(REPORT_FILENAME)
        print(f"SUCCESS! Report saved to: {os.path.abspath(REPORT_FILENAME)}")
    except Exception as e:
        print(f"Error saving PDF: {e}")


if __name__ == "__main__":
    generate_diffs()