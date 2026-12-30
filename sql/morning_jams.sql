-- The morning jam label in plain SQL. DuckDB; the same logic runs in Databricks SQL or Snowflake
-- after replacing the file path with a table name. Holidays are removed in src/ga400/jams.py.
WITH hourly AS (
  SELECT ts::DATE AS day, hour(ts) AS h, sum(vehicles) AS v
  FROM 'data/processed/hourly_counts.parquet'
  WHERE station = 'alpharetta' AND direction = 'S'
  GROUP BY 1, 2
), days AS (
  SELECT day,
         max(CASE WHEN h = 6 THEN v END)               AS flow_6am,
         min(CASE WHEN h BETWEEN 7 AND 9 THEN v END)   AS low_7_10,
         max(CASE WHEN h BETWEEN 10 AND 12 THEN v END) AS best_10_1
  FROM hourly GROUP BY day
)
SELECT day, dayname(day) AS weekday, flow_6am, low_7_10,
       round(low_7_10 / flow_6am, 2) AS ratio,
       low_7_10 < 0.85 * flow_6am AND best_10_1 > 1.05 * low_7_10 AS jammed
FROM days WHERE isodow(day) <= 5 ORDER BY day;
