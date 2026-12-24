# Frame-11 forecast

Forecasts the bubble's outline from the cleaned outlines of the frames before it, never reading the
frames forecast, and scores each forecast against the frame's own outline afterwards. The rules,
station by station round the traced outline (640 stations): `hold` (the last frame unchanged),
`speed` (moved on at its speed, as `MeasuredOutline` does outside its frames) and `bend` (the speed
changing as it did over the last three frames).

| File | What it does |
|---|---|
| `forecast.py` | Frames 4 to 11, each from the frames before it, every rule; writes `forecast.pkl` |
| `forecast_fig.py`, `forecast_fig2.py` | The forecast against the real frames 8 to 11 |
| `forecast_multi.py` | One, two and three frames ahead from each last known frame; writes `forecast_multi.pkl` |
| `forecast_multi_fig.py` | Three frames ahead from frames 6, 7 and 8 |

Usage: `python forecast.py data/processed/Series-1-w300/outline.npz forecast.pkl` (the same for
`forecast_multi.py`). The paper's forecast figure is made by `paper/flow-reversal/scripts/fig_forecast.py`.
