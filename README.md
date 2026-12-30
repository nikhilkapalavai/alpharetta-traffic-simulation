# GA 400 traffic forecast, Alpharetta

Forecasts traffic on GA 400 in Alpharetta, Georgia, up to three hours ahead, and predicts which mornings will jam.
Built on a full year of real hourly counts, tested only on months the model had not seen.

![Morning flow on jammed and clear days, and jams by weekday](reports/morning_jams.png)

## What it found

- **The southbound commute jammed on 181 of 250 workdays in 2025, and on none of the 51 Fridays.**
- **The hourly forecast beats every simple method.** Two hours ahead its average error is 158 vehicles an hour, 18% below the best simple method (95% range 14% to 21%).
- **Weather forecasts did not improve the model.** Recent counts and past patterns do almost all the work.
- **A model trained once goes stale.** Its error was 187; retraining monthly cut that to 158. A control on the same amount of data reached 170, so most of the gain is from staying current.
- **Concerts matter late at night.** On 32 show nights, southbound traffic at 11 p.m. was about 330 vehicles higher (34%) than in nearby weeks.
- **Predicting jams beats a simple rule only slightly.** The model called 177 of 189 mornings correctly; "every day but Friday" gets 175.

| Average error, vehicles an hour | 1 hour ahead | 2 hours | 3 hours |
| --- | --- | --- | --- |
| This model | **136** | **158** | **168** |
| Usual count, scaled to now | 151 | 193 | 223 |
| Usual count for that weekday and hour | 197 | 197 | 197 |
| Same hour last week | 253 | 253 | 253 |

## How a jam is read from counts

No public speed data covers this road. But when a road breaks down it carries *fewer* vehicles even though more people want to use it.
On jammed mornings the flow falls from about 5,700 vehicles at 6 a.m. to 3,500 at 8 a.m.; on clear mornings it holds steady.
A morning counts as jammed when its lowest hour from 7 to 10 a.m. is under 85% of the 6 a.m. flow and then recovers.
Days split cleanly into two groups, so moving that cut-off anywhere from 80% to 95% changes the total by only 8 days.

## Data

| Source | Used for |
| --- | --- |
| [US DOT Travel Monitoring Analysis System](https://geodata.bts.gov/datasets/5a9462b519854ec6a2334b3c0bdfc3c1), 2025, public domain | Hourly counts by lane, station 109 (GDOT 121-0458), GA 400 north of Mansell Rd |
| [Open-Meteo](https://open-meteo.com/en/docs) | Weather forecasts as issued a day earlier, so the model never sees the future |
| Fulton County Schools calendars | School days |
| [Songkick venue history](https://www.songkick.com/venues/15172-ameris-bank-amphitheatre/gigography) | Concert dates at Ameris Bank Amphitheatre |
| [511GA cameras](https://511ga.org/cctv) | Pictures for the vehicle counter |

## Camera vehicle counter

`cameras.py` rotates through 111 cameras on GA 400 and Alpharetta streets, one every 7 seconds, inside 511GA's limit of 10 calls a minute.
Each camera's picture changes about every 15 minutes, so following many cameras gives far more data than watching a few.

`vision.py` defines **RoadCount**, a small network built for these cameras. It learns from a large pretrained detector how many vehicles
are in a picture and where they are. It is tested on cameras it never trained on.
Results will be added once enough daylight pictures have been collected. Pictures stay on the collecting computer and are never published.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
cd src
python -m ga400.train_hourly      # hourly forecast and the data-source test, about a minute
python -m ga400.jams              # morning jam forecast
python -m ga400.drift             # retraining test
python -m ga400.concerts
python -m ga400.checks
python -m ga400.export            # tables for Power BI and the dashboard
```

On Windows, clone to a short path such as `C:\ga400`; long paths stop some packages from loading.
The processed data is in the repo. To rebuild it, download the US DOT file and run `python -m ga400.tmas <path to .gdb>`,
then `ga400.hourly` and `ga400.weather --start 2025-01-01 --end 2025-12-31`.

To see the dashboard, run `python -m http.server 8400 --bind 127.0.0.1` in the repo folder and open
<http://localhost:8400/dashboard/local.html>.

## Limits

- It forecasts vehicle counts, not speed. Jams are inferred from counts.
- The public counts end in December 2025, so this is a test on past data, not a live forecast.
- It does not cover the 2026 express-lane construction or crashes, which the public data does not include.
- One counter in one place. Results may differ elsewhere on the road.
- The concert list comes from a fan-maintained site and may miss shows.
