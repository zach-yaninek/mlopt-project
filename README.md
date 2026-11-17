# MLOPT project

This project uses hurricane forecasts and reported electricity outages to evaluate how to allocate a limited fleet of restoration crews.

- [Data and historical join](notebooks/01_data_and_join.ipynb) documents the county–storm dataset and the Hurricane Ian pilot.
- [Forecast models](notebooks/02_forecast_models.ipynb) and [model diagnostics](notebooks/03_model_diagnostics.ipynb) cover the regression and neighborhood models.
- [Crew allocation](notebooks/04_crew_allocation_proposal.ipynb) compares the allocation policies, including the continuous squared-error and SPO+ models.
- [Pipeline notes](storm_join/README.md) describe the source data, eligibility rules, and model fitting splits.

The notebooks display saved results and figures from [storm_join/results](storm_join/results). Use Python 3.13 with Jupyter, pandas, NumPy, and Matplotlib to rerun the analysis cells. The notebooks identify the additional dependencies for rebuilding models.

To rebuild the historical join, run `uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.build`, then `uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.candidate_features`, which rebuilds the forecast features the models read from the new table; the [pipeline notes](storm_join/README.md) list the model, evaluation and chart commands that follow. The build reads compact extracts of the outage records and forecasts committed under `storm_join/inputs/`, alongside the county boundaries, population, and best tracks. To regenerate those extracts, put the annual [EAGLE-I outage CSVs](https://doi.org/10.6084/m9.figshare.24237376) and any small auxiliary release files in `outage_data/`. Put the [NHC Atlantic A-deck archives](https://ftp.nhc.noaa.gov/atcf/archive/) for 2015–2025 in `nhc_data/atcf/`. Then run `python3 storm_join/extract_inputs.py` (on a Mac the command is `python3`; `python` does not exist), which needs only the standard library. The raw files are too large to commit. See the [pipeline notes](storm_join/README.md) for the label, window, and feature definitions.

To rebuild the Ian pilot, place [the 2022 TIGER/Line county ZIP](https://www2.census.gov/geo/tiger/TIGER2022/COUNTY/tl_2022_us_county.zip) in `hurricane_ian/` and the 2022 outage CSV in `outage_data/`. The pilot's advisory wind polygons and its derived county table are included.
