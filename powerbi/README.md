# Power BI

`data/` holds twelve small tables, ready to load. The report file itself (`.pbix`) is not included yet:
it has to be built in Power BI Desktop, which takes about 20 minutes with these steps.

1. **Get data > Folder**, choose `powerbi/data`, and load each CSV as its own table.
2. In **Model view**, relate `jam_days[date]` to `forecast_2h[date]` (one to many).
3. Add the measures below to `forecast_2h` and `jam_days`.
4. Build one page:
   - Cards: `Jam days`, `Forecast error`, `Improvement on usual`.
   - Line chart: `forecast_2h[hour]` by `actual`, `forecast`, `usual`, with slicers for `date` and `direction`.
   - Line chart: `morning_profile` by hour, jammed against clear.
   - Bar charts: `jam_by_weekday[jam_share_pct]` and `source_value[error_increase_pct]`.
   - Optional scatter: `camera_counts[detector]` against `camera_counts[roadcount]`, with `camera` as the detail.

```dax
Forecast error = AVERAGEX ( forecast_2h, ABS ( forecast_2h[forecast] - forecast_2h[actual] ) )
Usual error = AVERAGEX ( forecast_2h, ABS ( forecast_2h[usual] - forecast_2h[actual] ) )
Improvement on usual = DIVIDE ( [Usual error] - [Forecast error], [Usual error] )
Jam days = SUM ( jam_days[jam] )
Jam share = DIVIDE ( [Jam days], COUNTROWS ( jam_days ) )
```

With no filters, `Forecast error` should read 158 and `Jam days` 181. If they do not, a table loaded wrong.
