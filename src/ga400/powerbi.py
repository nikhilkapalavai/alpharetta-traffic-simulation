"""Write the Power BI project (powerbi/ga400.pbip) from the exported tables.

The report is saved as text (TMDL for the model, PBIR JSON for the pages) so Git can track it.
Running this again replaces any edits made to the report in Power BI Desktop.
"""
import json
import shutil
import uuid
from pathlib import Path

from .config import ROOT

HOME = ROOT / "powerbi"
MODEL, REPORT = "ga400.SemanticModel", "ga400.Report"
DATA_FOLDER = "C:\\ga400\\powerbi\\data\\"
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/"

BLUE, ORANGE, GREY, INK, SOFT = "#2a6fdb", "#d9622b", "#8d897f", "#1f1e1b", "#5f5c55"
WIDTH, HEIGHT = 1280, 720

# ---------------------------------------------------------------- model
# table: (description, csv file, [(column, csv column, type)], [(measure, DAX, format, description)])
INT, NUM, TEXT, DATE, TIME = "int64", "double", "string", "date", "dateTime"
TABLES = {
    "Mornings": (
        "One row per workday: did the southbound commute jam between 7 and 10 a.m.?", "jam_days.csv",
        [("Date", "date", DATE), ("Flow at 6 am", "flow_6am", NUM), ("Lowest flow 7 to 10", "low_7_10", NUM),
         ("Ratio", "ratio", NUM), ("Jammed", "jam", INT), ("Vehicles lost", "vehicles_lost", NUM),
         ("Chance night before", "p_night_before", NUM), ("Chance at 5 am", "p_5am", NUM)],
        [("Jam days", "SUM ( Mornings[Jammed] )", "#,##0", "Workdays when the morning commute jammed"),
         ("Workdays", "COUNTROWS ( Mornings )", "#,##0", "Workdays with counts"),
         ("Jam share", "DIVIDE ( [Jam days], [Workdays] )", "0%", "Share of workdays that jammed"),
         ("Friday jams", 'CALCULATE ( [Jam days], \'Calendar\'[Weekday] = "Friday" ) + 0', "#,##0",
          "Fridays when the morning commute jammed")]),
    "Forecasts": (
        "One row per hour and direction: the count, the forecast made two hours earlier, and the usual count.",
        "forecast_2h.csv",
        [("Date", "date", DATE), ("Hour", "hour", INT), ("Direction", "direction", TEXT), ("Actual", "actual", INT),
         ("Forecast", "forecast", INT), ("Usual", "usual", INT), ("Concert", "concert", INT), ("Holiday", "holiday", INT)],
        [("Forecast error", "AVERAGEX ( Forecasts, ABS ( Forecasts[Forecast] - Forecasts[Actual] ) )", "#,##0",
          "Average miss of the forecast, vehicles an hour"),
         ("Usual count error", "AVERAGEX ( Forecasts, ABS ( Forecasts[Usual] - Forecasts[Actual] ) )", "#,##0",
          "Average miss of always guessing the usual count, vehicles an hour"),
         ("Improvement on usual", "DIVIDE ( [Usual count error] - [Forecast error], [Usual count error] )", "0.0%",
          "How much smaller the forecast's average miss is than the usual count's"),
         ("Hours tested", "COUNTROWS ( Forecasts )", "#,##0", "Hours and directions tested"),
         ("Actual vehicles", "AVERAGE ( Forecasts[Actual] )", "#,##0", "Average vehicles an hour, counted"),
         ("Forecast vehicles", "AVERAGE ( Forecasts[Forecast] )", "#,##0", "Average vehicles an hour, forecast"),
         ("Usual vehicles", "AVERAGE ( Forecasts[Usual] )", "#,##0", "Average vehicles an hour, usual count")]),
    "Methods": (
        "Average error of the model and four simple methods, 1 to 3 hours ahead.", "error_by_horizon.csv",
        [("Hours ahead", "hours_ahead", INT), ("Method", "method", TEXT), ("Average error", "avg_error", NUM),
         ("Error percent", "error_pct", NUM)],
        [("Error 2 hours ahead", "CALCULATE ( SUM ( Methods[Average error] ), Methods[Hours ahead] = 2 )", "#,##0",
          "Average miss two hours ahead, vehicles an hour")]),
    "Morning profile": (
        "Average southbound vehicles an hour, 4 a.m. to noon, on clear and jammed workdays.", "morning_profile.csv",
        [("Hour", "hour", INT), ("Clear", "clear_mornings", NUM), ("Jammed", "jammed_mornings", NUM)],
        [("Clear mornings", "SUM ( 'Morning profile'[Clear] )", "#,##0", "Vehicles an hour on clear mornings"),
         ("Jammed mornings", "SUM ( 'Morning profile'[Jammed] )", "#,##0", "Vehicles an hour on jammed mornings")]),
    "Sources": (
        "How much the error grows when each kind of data is taken away.", "source_value.csv",
        [("Source", "source", TEXT), ("Increase", "error_increase_pct", NUM), ("Low", "low", NUM), ("High", "high", NUM)],
        [("Error increase without it", "DIVIDE ( SUM ( Sources[Increase] ), 100 )", "0.0%",
          "Growth in the average error when this data is left out")]),
    "Retraining": (
        "Average error each month, by how often the model was retrained.", "retraining.csv",
        [("Month start", "month", DATE), ("Usual", "usual_count", NUM), ("Once", "trained_once", NUM),
         ("Monthly", "retrained_monthly", NUM), ("Weekly", "retrained_weekly", NUM), ("Same size", "refreshed_same_size", NUM)],
        [("Trained once", "AVERAGE ( Retraining[Once] )", "#,##0", "Average miss if the model is never retrained"),
         ("Retrained monthly", "AVERAGE ( Retraining[Monthly] )", "#,##0", "Average miss if retrained every month")]),
    "Concerts": (
        "Extra vehicles on 32 show nights at Ameris Bank Amphitheatre, against nearby weeks.", "concert_effect.csv",
        [("Direction", "direction", TEXT), ("Hour", "hour", INT), ("Shows", "shows", INT), ("Extra", "median_extra", NUM),
         ("Low", "low", NUM), ("High", "high", NUM), ("Percent", "pct", NUM)],
        [("Extra vehicles", "SUM ( Concerts[Extra] )", "#,##0", "Median extra vehicles an hour on a show night")]),
    "Pictures": (
        "One row per picture from cameras the network never trained on.", "camera_counts.csv",
        [("Camera", "camera", TEXT), ("Time", "time", TIME), ("Detector", "detector", NUM), ("Network", "roadcount", NUM),
         ("Picture", "", TEXT)],
        [("Detector count", "AVERAGE ( Pictures[Detector] )", "0.0", "Vehicles the large detector found"),
         ("RoadCount count", "AVERAGE ( Pictures[Network] )", "0.0", "Vehicles our small network counted"),
         ("Gap to detector", "AVERAGEX ( Pictures, ABS ( Pictures[Network] - Pictures[Detector] ) )", "0.0",
          "Average difference between the two counts")]),
    "Camera summary": (
        "Overall camera results, including the check against 20 pictures counted by eye.", "camera_summary.csv",
        [("Error guessing", "error_guess", NUM), ("Eye pictures", "eye_pictures", INT), ("Eye error", "eye_error", NUM),
         ("Eye detector error", "eye_detector_error", NUM), ("Eye guess", "eye_guess", NUM)],
        [("Gap if guessing", "MAX ( 'Camera summary'[Error guessing] )", "0.0",
          "Gap to the detector when always guessing the average"),
         ("Miss against counts by eye", "MAX ( 'Camera summary'[Eye error] )", "0.0",
          "RoadCount's average miss on 20 pictures counted by eye"),
         ("Guessing against counts by eye", "MAX ( 'Camera summary'[Eye guess] )", "0.0",
          "Average miss of always guessing the average on the same 20 pictures")]),
}
CALENDAR = [("Date", DATE, None), ("Month number", INT, None), ("Month", TEXT, "Month number"),
            ("Weekday number", INT, None), ("Weekday", TEXT, "Weekday number")]
RELATED = [("Mornings", "Date"), ("Forecasts", "Date"), ("Retraining", "Month start")]
FORMATS = {INT: "0", DATE: "ddd, mmm d", TIME: "General Date"}
M_TYPES = {INT: "Int64.Type", NUM: "type number", TEXT: "type text", DATE: "type date", TIME: "type datetime"}


def tag(*parts: str) -> str:
    """The same ID every run, so Git only shows real changes."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "/".join(("ga400", *parts))))


def quoted(name: str) -> str:
    return name if name.isalnum() else f"'{name}'"


def column(table: str, name: str, kind: str, source: str, sort: str | None = None, key=False, hidden=False) -> list[str]:
    out = [f"\tcolumn {quoted(name)}", f"\t\tdataType: {'dateTime' if kind in (DATE, TIME) else kind}"]
    out += ["\t\tisHidden"] * hidden + ["\t\tisKey"] * key
    if kind in FORMATS:
        out.append(f"\t\tformatString: {FORMATS[kind]}")
    out += [f"\t\tlineageTag: {tag(table, name)}", "\t\tsummarizeBy: none", f"\t\tsourceColumn: {source}"]
    if sort:
        out.append(f"\t\tsortByColumn: {quoted(sort)}")
    if kind == DATE:
        out += ["", "\t\tannotation UnderlyingDateTimeDataType = Date"]
    return out + [""]


def partition(name: str, steps: list[str]) -> list[str]:
    body = ["\t\t\t\tlet"] + ["\t\t\t\t    " + s for s in steps] + ["\t\t\t\tin", f"\t\t\t\t    {steps[-1].split(' = ')[0]}"]
    return [f"\tpartition {quoted(name)} = m", "\t\tmode: import", "\t\tsource =", *body, ""]


def table(name: str) -> str:
    about, file, columns, measures = TABLES[name]
    out = [f"/// {about}", f"table {quoted(name)}", f"\tlineageTag: {tag(name)}", ""]
    for measure, dax, fmt, note in measures:
        out += [f"\t/// {note}", f"\tmeasure {quoted(measure)} = {dax}", f"\t\tformatString: {fmt}",
                f"\t\tlineageTag: {tag(name, 'measure', measure)}", ""]
    for col, source, kind in columns:
        out += column(name, col, kind, source or col)

    real = [(source, kind) for _, source, kind in columns if source]
    names = ", ".join(f'"{s}"' for s, _ in real)
    steps = [f'Source = Csv.Document(File.Contents(DataFolder & "{file}"), [Delimiter = ",", Encoding = 65001]),',
             "Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),"]
    last = "Headers"
    if name == "Retraining":  # 2025-04 becomes April 1, so the table can join the calendar
        steps.append('Months = Table.TransformColumns(Headers, {{"month", each _ & "-01", type text}}),')
        last = "Months"
    steps.append(f"Blanks = Table.ReplaceValue({last}, \"\", null, Replacer.ReplaceValue, {{{names}}}),")
    types = ", ".join(f'{{"{s}", {M_TYPES[k]}}}' for s, k in real)
    typed = f"Table.TransformColumnTypes(Blanks, {{{types}}}, \"en-US\")"
    if name == "Pictures":
        steps += [f"Typed = {typed},",
                  'Named = Table.AddColumn(Typed, "Picture", each [camera] & ", " & DateTime.ToText([time], "h:mm tt", "en-US"), type text)']
    else:
        steps.append(f"Typed = {typed}")
    out += partition(name, steps)
    return "\n".join(out)


def calendar() -> str:
    out = ["/// Every day of 2025, shared by the tables with dates.", "table Calendar", f"\tlineageTag: {tag('Calendar')}",
           "\tdataCategory: Time", ""]
    for name, kind, sort in CALENDAR:
        out += column("Calendar", name, kind, name, sort, key=name == "Date", hidden="number" in name)
    out += partition("Calendar", [
        "Days = List.Dates(#date(2025, 1, 1), 365, #duration(1, 0, 0, 0)),",
        "Dates = Table.FromColumns({Days}, type table [Date = date]),",
        'MonthNumber = Table.AddColumn(Dates, "Month number", each Date.Month([Date]), Int64.Type),',
        'MonthName = Table.AddColumn(MonthNumber, "Month", each Date.ToText([Date], "MMM", "en-US"), type text),',
        'DayNumber = Table.AddColumn(MonthName, "Weekday number", each Date.DayOfWeek([Date], Day.Monday), Int64.Type),',
        'DayName = Table.AddColumn(DayNumber, "Weekday", each Date.DayOfWeekName([Date], "en-US"), type text)'])
    return "\n".join(out)


def model_files() -> dict[str, str]:
    names = ["Calendar", *TABLES]
    files = {
        "definition.pbism": as_json({"$schema": SCHEMA + "item/semanticModel/definitionProperties/1.0.0/schema.json",
                                     "version": "4.2", "settings": {}}),
        "definition/database.tmdl": "database\n\tcompatibilityLevel: 1600\n",
        "definition/model.tmdl": "\n".join([
            "model Model", "\tculture: en-US", "\tdefaultPowerBIDataSourceVersion: powerBI_V3", "\tdiscourageImplicitMeasures",
            "\tsourceQueryCulture: en-US", "\tdataAccessOptions", "\t\tlegacyRedirects", "\t\treturnErrorValuesAsNull", "",
            f"annotation PBI_QueryOrder = {json.dumps(['DataFolder', *names])}", "",
            "annotation __PBI_TimeIntelligenceEnabled = 0", "", *[f"ref table {quoted(n)}" for n in names], ""]),
        "definition/expressions.tmdl": "\n".join([
            "/// The folder that holds the CSV files. It must end with a backslash.",
            f'expression DataFolder = "{DATA_FOLDER}" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]',
            f"\tlineageTag: {tag('DataFolder')}", "", "\tannotation PBI_ResultType = Text", ""]),
        "definition/relationships.tmdl": "\n".join(
            f"relationship {tag('relationship', t)}\n\tfromColumn: {quoted(t)}.{quoted(c)}\n\ttoColumn: Calendar.Date\n" for t, c in RELATED),
        "definition/tables/Calendar.tmdl": calendar(),
    }
    return files | {f"definition/tables/{n}.tmdl": table(n) for n in TABLES}


# ---------------------------------------------------------------- report
def as_json(data: dict) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def lit(value) -> dict:
    if isinstance(value, bool):
        text = str(value).lower()
    elif isinstance(value, (int, float)):
        text = f"{value}D"
    elif value.startswith("datetime'"):
        text = value
    else:
        text = "'" + value.replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": text}}}


def color(value: str) -> dict:
    return {"solid": {"color": lit(value)}}


def props(selector: dict | None = None, **values) -> dict:
    out = {"properties": {k: v if isinstance(v, dict) else lit(v) for k, v in values.items()}}
    return out | ({"selector": selector} if selector else {})


def field(name: str) -> dict:
    """'Table.Name' as a report field: a measure if the table has one by that name, otherwise a column."""
    entity, prop = name.split(".")
    kind = "Measure" if entity in TABLES and prop in [m[0] for m in TABLES[entity][3]] else "Column"
    return {kind: {"Expression": {"SourceRef": {"Entity": entity}}, "Property": prop}}


def roles(**wells) -> dict:
    state = {}
    for role, names in wells.items():
        items = [{"field": field(n), "queryRef": n, "nativeQueryRef": n.split(".")[1]} for n in names]
        if role in ("Category", "Rows"):
            items[0]["active"] = True
        state[role] = {"projections": items}
    return {"queryState": state}


def sort_by(name: str, direction: str) -> dict:
    return {"sort": [{"field": field(name), "direction": direction}]}


def visual(name: str, kind: str, box: tuple, query=None, objects=None, title="", subtitle="", alt="", frame=True) -> dict:
    x, y, w, h = box
    outer = {"title": [props(show=bool(title), **({"text": title, "fontSize": 12, "bold": True, "fontColor": color(INK)} if title else {}))],
             "background": [props(show=frame, **({"color": color("#ffffff"), "transparency": 0} if frame else {}))],
             "border": [props(show=frame, **({"color": color("#e4e1da"), "radius": 6} if frame else {}))]}
    if subtitle:
        outer["subTitle"] = [props(show=True, text=subtitle, fontSize=10, fontColor=color(SOFT))]
    if alt:
        outer["general"] = [props(altText=alt)]
    body = {"visualType": kind}
    if query:
        body["query"] = query
    body |= {"objects": objects or {}, "visualContainerObjects": outer, "drillFilterOtherVisuals": True}
    return {"$schema": SCHEMA + "item/report/definition/visualContainer/2.8.0/schema.json", "name": name,
            "position": {"x": x, "y": y, "z": 0, "height": h, "width": w, "tabOrder": 0}, "visual": body}


def words(name: str, box: tuple, text: str, size: int, ink: str, bold=False) -> dict:
    style = {"fontSize": f"{size}pt", "color": ink} | ({"fontWeight": "bold"} if bold else {})
    paragraphs = [{"textRuns": [{"value": text, "textStyle": style}]}]
    return visual(name, "textbox", box, objects={"general": [{"properties": {"paragraphs": paragraphs}}]}, frame=False)


def card(name: str, box: tuple, measure: str) -> dict:
    return visual(name, "card", box, roles(Values=[measure]), alt=measure.split(".")[1], objects={
        "labels": [props(fontSize=24, labelDisplayUnits=1, color=color(INK))],
        "categoryLabels": [props(show=True, fontSize=10, color=color(SOFT))]})


def cards(measures: list[str], y=112, h=92, left=32, right=1248) -> list[dict]:
    w = (right - left - 16 * (len(measures) - 1)) / len(measures)
    return [card(f"card-{i + 1}", (left + i * (w + 16), y, w, h), m) for i, m in enumerate(measures)]


def slicer(name: str, box: tuple, column_name: str, title: str, only: str = "") -> dict:
    entity, prop = column_name.split(".")
    objects = {"data": [props(mode="Dropdown")], "header": [props(show=False)]}
    if only:  # start on one date, one date at a time
        where = {"In": {"Expressions": [{"Column": {"Expression": {"SourceRef": {"Source": "t"}}, "Property": prop}}],
                        "Values": [[{"Literal": {"Value": only}}]]}}
        objects["selection"] = [props(singleSelect=True)]
        objects["general"] = [{"properties": {"filter": {"filter": {
            "Version": 2, "From": [{"Name": "t", "Entity": entity, "Type": 0}], "Where": [{"Condition": where}]}}}}]
    return visual(name, "slicer", box, roles(Values=[column_name]), objects, title=title, alt=f"Choose: {title}")


def chart(name, kind, box, category, values, title, subtitle, x_title, y_title, colors=(), series="", legend=None,
          labels=False, sort=None, paint=None, extra=None) -> dict:
    horizontal = kind == "clusteredBarChart"
    query = roles(Category=[category], Y=values, **({"Series": [series]} if series else {}))
    query["sortDefinition"] = sort or sort_by(category, "Ascending")
    points = [props({"metadata": v}, fill=color(c)) if len(values) > 1 else props(fill=color(c)) for v, c in zip(values, colors)]
    for value, c in (paint or {}).items():  # color one bar or one series by its value
        match = {"Comparison": {"ComparisonKind": 0, "Left": field(series or category), "Right": {"Literal": {"Value": f"'{value}'"}}}}
        points.append(props({"data": [{"scopeId": match}]}, fill=color(c)))
    legend = len(values) > 1 or bool(series) if legend is None else legend
    objects = {
        "categoryAxis": [props(axisType="Categorical", showAxisTitle=bool(x_title), **({"titleText": x_title} if x_title else {}))],
        "valueAxis": [props(show=not (horizontal and labels), showAxisTitle=bool(y_title), labelDisplayUnits=1,
                            **({"titleText": y_title} if y_title else {}), **(extra or {}))],
        "legend": [props(show=legend, position="Top", showTitle=False)],
        "labels": [props(show=labels, labelDisplayUnits=1)]}
    if points:
        objects["dataPoint"] = points
    if kind == "lineChart":
        objects["lineStyles"] = [props(strokeWidth=2)]
    return visual(name, kind, box, query, objects, title, subtitle, alt=f"{title}. {subtitle}")


def scatter(name: str, box: tuple, top: int) -> dict:
    query = roles(Category=["Pictures.Picture"], X=["Pictures.Detector count"], Y=["Pictures.RoadCount count"])
    axis = dict(start=0, end=top, showAxisTitle=True)
    return visual(name, "scatterChart", box, query, {
        "categoryAxis": [props(**axis, titleText="Vehicles the large detector found")],
        "valueAxis": [props(**axis, titleText="Vehicles RoadCount counted")],
        "legend": [props(show=False)], "dataPoint": [props(fill=color(BLUE))], "bubbles": [props(bubbleSize=-10)]},
        "Each dot is one picture from a camera the network never trained on",
        "Dots below the diagonal are undercounts, and most busy scenes fall there",
        "Scatter chart of RoadCount's count against the large detector's count, one dot per picture")


def pages() -> list[tuple[str, str, list[dict]]]:
    def head(title: str, text: str) -> list[dict]:
        return [words("title", (24, 14, 1232, 46), title, 20, INK, bold=True), words("note", (24, 62, 1232, 42), text, 11, SOFT)]

    top, tall, left, right = 220, 476, (32, 220, 600, 476), (648, 220, 600, 476)
    biggest = sort_by("Sources.Error increase without it", "Descending")
    return [
        ("mornings", "When it jams", [
            *head("The morning commute jams almost every workday except Friday",
                  "GA 400 southbound north of Mansell Road, 2025. A jam is read from the counts: a road that is full moves fewer vehicles, not more."),
            *cards(["Mornings.Jam days", "Mornings.Workdays", "Mornings.Jam share", "Mornings.Friday jams"]),
            chart("by-weekday", "clusteredColumnChart", (32, top, 392, tall), "Calendar.Weekday", ["Mornings.Jam share"],
                  "No Friday jammed", "Share of workdays, 7 to 10 a.m.", "", "", [BLUE], labels=True),
            chart("by-month", "clusteredColumnChart", (440, top, 392, tall), "Calendar.Month", ["Mornings.Jam share"],
                  "Fewest jams from November to January", "Share of workdays, 7 to 10 a.m.", "", "", [BLUE], labels=True),
            chart("profile", "lineChart", (848, top, 400, tall), "Morning profile.Hour",
                  ["Morning profile.Clear mornings", "Morning profile.Jammed mornings"],
                  "Flow drops when the road jams", "Average vehicles an hour, southbound", "Hour of the day", "", [BLUE, ORANGE],
                  extra={"start": 0})]),
        ("forecast", "Forecast", [
            *head("Two hours ahead, the forecast misses by about 158 vehicles an hour",
                  "Tested month by month from April to December 2025 on months the model had not seen. Pick a direction or month to see how it changes."),
            slicer("pick-direction", (32, 112, 200, 92), "Forecasts.Direction", "Direction"),
            slicer("pick-month", (248, 112, 200, 92), "Calendar.Month", "Month"),
            *cards(["Forecasts.Forecast error", "Forecasts.Usual count error", "Forecasts.Improvement on usual", "Forecasts.Hours tested"], left=464),
            chart("by-hour", "lineChart", (32, top, 600, tall), "Forecasts.Hour", ["Forecasts.Forecast error", "Forecasts.Usual count error"],
                  "The gain is largest in the rush hours", "Average miss by hour, vehicles an hour", "Hour of the day", "", [BLUE, GREY],
                  extra={"start": 0}),
            chart("by-month", "clusteredColumnChart", (648, top, 600, 230), "Calendar.Month",
                  ["Forecasts.Forecast error", "Forecasts.Usual count error"], "The forecast holds up in the holiday months",
                  "Average miss by month, vehicles an hour", "", "", [BLUE, GREY]),
            chart("by-method", "clusteredBarChart", (648, 466, 600, 230), "Methods.Method", ["Methods.Error 2 hours ahead"],
                  "The model beats every simple method", "Average miss two hours ahead (not changed by the filters)", "", "", [GREY], labels=True,
                  sort=sort_by("Methods.Error 2 hours ahead", "Ascending"), paint={"This model": BLUE})]),
        ("one-day", "One day", [
            *head("One day up close",
                  "Starts on an ordinary Thursday. Try Thu, Nov 27 (Thanksgiving) to see the forecast adjust when traffic is nothing like usual."),
            slicer("pick-date", (32, 112, 200, 92), "Forecasts.Date", "Date", only="datetime'2025-10-16T00:00:00'"),
            slicer("pick-direction", (248, 112, 200, 92), "Forecasts.Direction", "Direction"),
            *cards(["Forecasts.Forecast error", "Forecasts.Usual count error", "Forecasts.Improvement on usual"], left=464),
            chart("day", "lineChart", (32, top, 1216, tall), "Forecasts.Hour",
                  ["Forecasts.Actual vehicles", "Forecasts.Forecast vehicles", "Forecasts.Usual vehicles"],
                  "Counted, forecast and usual traffic", "Vehicles an hour; both directions are averaged unless you pick one", "Hour of the day", "",
                  [INK, BLUE, ORANGE], extra={"start": 0})]),
        ("drivers", "What matters", [
            *head("Recent counts and history do the work; the weather forecast does not help",
                  "Each kind of data was taken away in turn, and the model was trained and tested again without it."),
            chart("sources", "clusteredBarChart", (32, 112, 600, 584), "Sources.Source", ["Sources.Error increase without it"],
                  "How much worse the forecast gets without each source", "Below zero means the forecast was better without it", "", "",
                  [BLUE], labels=True, sort=biggest),
            chart("retraining", "lineChart", (648, 112, 600, 284), "Calendar.Month", ["Retraining.Trained once", "Retraining.Retrained monthly"],
                  "Retraining every month keeps the error down", "Average miss two hours ahead, vehicles an hour", "", "", [GREY, BLUE],
                  extra={"start": 0}),
            chart("concerts", "clusteredColumnChart", (648, 412, 600, 284), "Concerts.Hour", ["Concerts.Extra vehicles"],
                  "Concerts add the most traffic at 11 p.m.", "Median extra vehicles an hour on 32 show nights", "Hour of the day", "",
                  series="Concerts.Direction", paint={"Northbound": BLUE, "Southbound": ORANGE})]),
        ("cameras", "Cameras", [
            *head("A small network can tell busy roads from quiet ones, but not count exactly",
                  "RoadCount learned from a large detector's counts, so it repeats that detector's mistakes. Daylight pictures from one day, no rush hour in training."),
            scatter("pictures", (32, 112, 744, 584), 36),
            card("card-1", (792, 112, 456, 134), "Pictures.Gap to detector"),
            card("card-2", (792, 262, 456, 134), "Camera summary.Gap if guessing"),
            card("card-3", (792, 412, 456, 134), "Camera summary.Miss against counts by eye"),
            card("card-4", (792, 562, 456, 134), "Camera summary.Guessing against counts by eye")]),
    ]


def report_files() -> dict[str, str]:
    base = "item/report/definition/"
    theme = {"name": "CY26SU04", "reportVersionAtImport": {"visual": "2.8.0", "report": "3.2.0", "page": "2.3.1"}, "type": "SharedResources"}
    files = {
        "definition.pbir": as_json({"$schema": SCHEMA + "item/report/definitionProperties/2.0.0/schema.json", "version": "4.0",
                                    "datasetReference": {"byPath": {"path": f"../{MODEL}"}}}),
        "definition/version.json": as_json({"$schema": SCHEMA + base + "versionMetadata/1.0.0/schema.json", "version": "2.0.0"}),
        "definition/report.json": as_json({
            "$schema": SCHEMA + base + "report/3.2.0/schema.json", "themeCollection": {"baseTheme": theme},
            "resourcePackages": [{"name": "SharedResources", "type": "SharedResources", "items": [
                {"name": "CY26SU04", "path": "BaseThemes/CY26SU04.json", "type": "BaseTheme"}]}],
            "settings": {"useStylableVisualContainerHeader": True, "defaultDrillFilterOtherVisuals": True, "useEnhancedTooltips": True}}),
        "definition/pages/pages.json": as_json({"$schema": SCHEMA + base + "pagesMetadata/1.0.0/schema.json",
                                                "pageOrder": [p[0] for p in pages()], "activePageName": pages()[0][0]}),
    }
    for name, title, visuals in pages():
        files[f"definition/pages/{name}/page.json"] = as_json({
            "$schema": SCHEMA + base + "page/2.0.0/schema.json", "name": name, "displayName": title, "displayOption": "FitToPage",
            "height": HEIGHT, "width": WIDTH, "objects": {"background": [props(color=color("#f7f6f3"), transparency=0)]}})
        for order, item in enumerate(visuals):
            item["position"] |= {"z": order * 1000, "tabOrder": order * 1000}
            item["name"] = f"{name}-{item['name']}"
            files[f"definition/pages/{name}/visuals/{item['name']}/visual.json"] = as_json(item)
    return files


def write(folder: Path, files: dict[str, str]) -> None:
    shutil.rmtree(folder / "definition", ignore_errors=True)
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    write(HOME / MODEL, model_files())
    write(HOME / REPORT, report_files())
    (HOME / "ga400.pbip").write_text(as_json({
        "$schema": SCHEMA + "pbip/pbipProperties/1.0.0/schema.json", "version": "1.0",
        "artifacts": [{"report": {"path": REPORT}}], "settings": {"enableAutoRecovery": True}}), encoding="utf-8", newline="\n")
    print(f"wrote {HOME / 'ga400.pbip'}: {len(TABLES) + 1} tables, {len(pages())} pages")


if __name__ == "__main__":
    main()
