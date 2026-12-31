# Power BI report

`ga400.pbip` is a five-page report on the results: when the road jams, how good the forecast is, one day up close,
what data matters, and the camera model. It is saved as text files, so Git can show what changed.

## Open it

1. Install [Power BI Desktop](https://powerbi.microsoft.com/desktop/) (free, Windows only).
2. Clone the repo to `C:\ga400`. Power BI cannot save projects in long folder paths.
3. Open `C:\ga400\powerbi\ga400.pbip` and choose **Home > Refresh** to load the data.

If the repo is in another folder, choose **Transform data > Edit parameters** and set `DataFolder` to your
`powerbi\data\` folder, ending with a backslash.

## Check the numbers

With no filters, the report should show:

| Page | Number | Value |
|---|---|---|
| When it jams | Jam days, workdays, jam share, Friday jams | 181, 250, 72%, 0 |
| Forecast | Forecast error, usual count error, improvement | 158, 197, 19.9% |
| Cameras | Gap to detector, gap if guessing | 2.4, 5.7 |

The README's 18% compares the forecast with the best simple method. The 19.9% here compares it with the usual count.

## How it is built

- `ga400.SemanticModel`: nine tables loaded from `data/`, a shared calendar table, three relationships and 24 DAX measures.
- `ga400.Report`: the pages.
- `python -m ga400.powerbi` (run from `src`) writes both folders. **It replaces any edits made in Power BI Desktop**, so after
  changing the report by hand, do not run it again.

## What has been tested

The page files match Microsoft's published schemas, and Microsoft's own library reads the model. All loading steps, relationships and
measures were run in Excel, which uses the same data engine, and matched separate calculations in Python.
The report has not been opened in Power BI Desktop yet, so small layout fixes may be needed.
