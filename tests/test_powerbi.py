"""The generated Power BI project: its fields exist, match the CSV files, and nothing overlaps."""
import json

import pandas as pd
import pytest

from ga400 import powerbi


def used_fields(node):
    """Every (kind, table, field) mentioned anywhere in a visual."""
    if isinstance(node, dict):
        for kind in ("Measure", "Column"):
            entity = node.get(kind, {}).get("Expression", {}).get("SourceRef", {}).get("Entity") if isinstance(node.get(kind), dict) else None
            if entity:
                yield kind, entity, node[kind]["Property"]
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from used_fields(item)


@pytest.mark.parametrize("name", powerbi.TABLES)
def test_columns_are_in_the_csv_file(name):
    _, file, columns, _ = powerbi.TABLES[name]
    header = pd.read_csv(powerbi.HOME / "data" / file, nrows=0).columns
    assert {source for _, source, _ in columns if source} <= set(header)


def test_measure_names_are_unique_and_never_match_a_column():
    measures = [m[0].lower() for t in powerbi.TABLES.values() for m in t[3]]
    assert len(measures) == len(set(measures))
    for _, _, columns, own in powerbi.TABLES.values():
        assert not {m[0].lower() for m in own} & {c[0].lower() for c in columns}


def test_every_field_on_a_page_is_in_the_model():
    known = {("Column", "Calendar", c[0]) for c in powerbi.CALENDAR}
    for table, (_, _, columns, measures) in powerbi.TABLES.items():
        known |= {("Column", table, c[0]) for c in columns} | {("Measure", table, m[0]) for m in measures}
    for page, _, visuals in powerbi.pages():
        for item in visuals:
            assert set(used_fields(item)) <= known, f"{page}: {item['name']}"


def test_visuals_fit_the_page_without_overlapping():
    for page, _, visuals in powerbi.pages():
        boxes = [(v["name"], *(v["position"][k] for k in ("x", "y", "width", "height"))) for v in visuals]
        assert len({b[0] for b in boxes}) == len(boxes), page
        for i, (name, x, y, w, h) in enumerate(boxes):
            assert x >= 0 and y >= 0 and x + w <= powerbi.WIDTH and y + h <= powerbi.HEIGHT, f"{page}: {name}"
            for other, a, b, c, d in boxes[:i]:
                assert x >= a + c or a >= x + w or y >= b + d or b >= y + h, f"{page}: {name} covers {other}"


def test_report_points_to_its_model_and_pages():
    files = powerbi.report_files()
    assert json.loads(files["definition.pbir"])["datasetReference"]["byPath"]["path"] == f"../{powerbi.MODEL}"
    order = json.loads(files["definition/pages/pages.json"])["pageOrder"]
    assert all(f"definition/pages/{p}/page.json" in files for p in order)
