# Reference tables

- `school_2025.csv`: weekdays without students, Fulton County Schools (Georgia), from the district's
  2024-25 calendar (revised 12/14/23) and 2025-26 calendar (approved 04/24/25).
- `concerts_2025.csv`: past shows at Ameris Bank Amphitheatre, Alpharetta, from the
  [Songkick venue history](https://www.songkick.com/venues/15172-ameris-bank-amphitheatre/gigography).
  Songkick is maintained by its users, so a show may be missing. No start times are listed there.

## eye_counts.csv
Vehicles counted in 20 pictures from cameras the counting model never trains on: 12 from around noon
and 8 from just after 5 p.m. on December 30, 2026. The counts were written down before the final model
was trained and without seeing its counts for these pictures. An AI assistant read them from the pictures,
not a person, and far-away cars are a few pixels wide, so counts above about 15 are estimates.
Parked cars are included, because the detector that makes the training labels counts them too.
The detector's labels for picture 7 (camera 23298) had already been seen; the other 19 were blind.
