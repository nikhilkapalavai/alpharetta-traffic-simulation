-- Run from the repo folder with DuckDB: every query should return zero rows.
-- Each hour of 2025 has all 8 lanes at the Alpharetta counter.
SELECT ts, count(*) AS lanes FROM 'data/processed/hourly_counts.parquet'
WHERE station = 'alpharetta' GROUP BY ts HAVING count(*) <> 8;

-- No lane carries an impossible number of vehicles.
SELECT * FROM 'data/processed/hourly_counts.parquet' WHERE vehicles < 0 OR vehicles > 2800;

-- No hour is counted twice.
SELECT station, direction, lane, ts FROM 'data/processed/hourly_counts.parquet'
GROUP BY ALL HAVING count(*) > 1;

-- Weather exists for every hour.
SELECT c.ts FROM (SELECT DISTINCT ts FROM 'data/processed/hourly_counts.parquet') c
LEFT JOIN 'data/processed/weather.parquet' w USING (ts) WHERE w.ts IS NULL;
