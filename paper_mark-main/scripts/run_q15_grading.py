"""Q15 sample manifests, historical topic scores, and numeric parsing."""

from fractions import Fraction
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "outputs/grading_pilot_20261121"
WORKBOOK = ROOT / "data/student_answer/Math_masked/数学.xlsx"
MAX_POINTS = 13
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def development_samples():
    manifest = load(PILOT / "manifest_with_candidate_regions.json")["items"]
    extra = load(PILOT / "q15_development_expansion.json")["items"]
    rows = [row for row in manifest + extra if row["question"] == 15 and row["split"] == "development"]
    held_students = {row["student"] for row in manifest if row["split"] == "holdout"}
    students = {row["student"] for row in rows}
    if len(students) != len(rows) or students & held_students:
        raise ValueError("开发样本重复或与留出集重叠")
    return rows


def read_workbook(path):
    with ZipFile(path) as archive:
        strings = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            strings = ["".join(node.text or "" for node in item.findall(".//s:t", NS)) for item in shared]
        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))

    table = []
    for row in sheet.findall("s:sheetData/s:row", NS):
        cells = {}
        for cell in row:
            column = "".join(letter for letter in cell.attrib["r"] if letter.isalpha())
            value = cell.findtext("s:v", namespaces=NS)
            if cell.get("t") == "s" and value is not None:
                value = strings[int(value)]
            elif cell.get("t") == "inlineStr":
                value = "".join(node.text or "" for node in cell.findall(".//s:t", NS))
            cells[column] = value
        table.append(cells)
    if table[1].get("A") != "学生标号" or table[1].get("Q") != "15(13)":
        raise ValueError("Excel 表头与第 15 题映射不符")
    scores = {}
    for row in table[2:]:
        student, value = row.get("A"), row.get("Q")
        if not student and value is None:
            continue
        if not student or not student.isdigit() or student in scores or value is None:
            raise ValueError("Excel 学生标号重复、无效或缺失得分")
        score = float(value)
        if not math.isfinite(score) or not 0 <= score <= MAX_POINTS:
            raise ValueError("Excel 存在超出第 15 题满分的得分")
        scores[student] = score
    return scores


NUMERIC = re.compile(r"(?<![\d.])[+-]?\d+(?:\.\d+)?(?:\s*/\s*\d+|\s*%)?(?![\d.])")


def value_of(text):
    clean = str(text).strip().rstrip("分").strip()
    latex = re.fullmatch(r"\$?\\(?:dfrac|frac)\{(\d+)\}\{(\d+)\}\$?", clean)
    if latex:
        clean = f"{latex[1]}/{latex[2]}"
    if not NUMERIC.fullmatch(clean):
        return None
    clean = re.sub(r"\s+", "", clean)
    try:
        return Fraction(clean[:-1]) / 100 if clean.endswith("%") else Fraction(clean)
    except (ValueError, ZeroDivisionError):
        return None
