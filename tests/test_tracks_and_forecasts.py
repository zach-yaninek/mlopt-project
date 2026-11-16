"""Forecast-track features, best-track exposure windows, and A-deck track parsing."""

import gzip
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import box

from storm_join import forecasts, tracks
from storm_join.build import BEST_TRACKS, County, read_counties
from storm_join.forecasts import Forecast, TrackPoint


TO_ALBERS = Transformer.from_crs(4326, 5070, always_xy=True)
TO_LONLAT = Transformer.from_crs(5070, 4326, always_xy=True)


def square_county(fips, center_lonlat, half_meters):
    x, y = TO_ALBERS.transform(*center_lonlat)
    geometry = box(x - half_meters, y - half_meters, x + half_meters, y + half_meters)
    return County(fips, fips, 1.0, geometry, geometry.area)


def test_forecast_track_features_on_synthetic_track():
    cycle = datetime(2022, 9, 26, 0, tzinfo=UTC)
    # Move due east in Albers coordinates: 0 km at TAU 3, 120 km at TAU 15 (10 km/h).
    x0, y0 = TO_ALBERS.transform(-85.0, 27.0)
    positions = [(3, x0, 60), (15, x0 + 120_000, 90)]
    track = tuple(
        TrackPoint(cycle + timedelta(hours=tau), tau, *TO_LONLAT.transform(x, y0), wind)
        for tau, x, wind in positions
    )
    forecast = Forecast("AL092022", cycle, cycle + timedelta(hours=3), "OFCL", (), (), track)
    lon, lat = TO_LONLAT.transform(x0 + 60_000, y0 + 25_000)
    county = square_county("12001", (lon, lat), 5_000)
    inside = square_county("12003", TO_LONLAT.transform(x0 + 30_000, y0), 5_000)
    features = tracks.forecast_track_features(forecast, [county, inside])

    near = features["12001"]
    assert near["fcst_closest_approach_km"] == pytest.approx(20.0, abs=0.5)  # 25 km north minus 5 km half-width
    assert near["fcst_closest_approach_hours"] == 6.0  # x0 + 60 km at 10 km/h after issue
    assert near["fcst_vmax_at_closest_approach_kt"] == pytest.approx(75.0)
    assert near["fcst_forward_speed_kmh"] == pytest.approx(10.0, rel=0.02)

    crossed = features["12003"]
    assert crossed["fcst_closest_approach_km"] == 0.0
    assert crossed["fcst_closest_approach_hours"] == 3.0  # first hour inside the county (25 km east edge)


def test_track_requires_issue_position():
    cycle = datetime(2022, 9, 26, tzinfo=UTC)
    forecast = Forecast("AL092022", cycle, cycle + timedelta(hours=3), "OFCL", (), (),
                        (TrackPoint(cycle + timedelta(hours=12), 12, -85.0, 27.0, 50),))
    with pytest.raises(ValueError, match="TAU=3"):
        tracks.forecast_track_features(forecast, [])


def test_window_rules():
    issue = datetime(2020, 9, 12, 3, tzinfo=UTC)
    assert tracks.outcome_window_end(issue, None) == (issue + timedelta(hours=96), "minimum_96h")
    assert tracks.outcome_window_end(issue, issue + timedelta(hours=10))[1] == "minimum_96h"
    assert tracks.outcome_window_end(issue, issue + timedelta(hours=100)) == (
        issue + timedelta(hours=172), "exposure_plus_72h")
    assert tracks.outcome_window_end(issue, issue + timedelta(hours=200)) == (
        issue + timedelta(hours=240), "capped_240h")


def test_best_track_parsing_for_sally():
    sally = tracks.read_best_tracks(BEST_TRACKS, {"AL192020"})["AL192020"]
    landfall = next(fix for fix in sally if fix.time == datetime(2020, 9, 16, 9, 45, tzinfo=UTC))
    assert (landfall.latitude, landfall.longitude) == (30.3, -87.7)
    assert landfall.radii_34_nm == (90, 110, 80, 70)
    assert all(a.time < b.time for a, b in zip(sally, sally[1:]))


@pytest.fixture(scope="module")
def conus():
    counties = read_counties()
    return counties, STRtree([county.geometry for county in counties]), {c.fips: i for i, c in enumerate(counties)}


def test_sally_window_reaches_alabama_landfall(conus):
    counties, tree, index = conus
    sally = tracks.read_best_tracks(BEST_TRACKS, {"AL192020"})["AL192020"]
    issue = datetime(2020, 9, 12, 3, tzinfo=UTC)
    roster = [index["01003"], index["12033"], index["48201"]]
    last = tracks.last_exposures(sally, issue, roster, counties, tree)
    assert index["48201"] not in last  # Harris County, TX is never near Sally
    end, rule = tracks.outcome_window_end(issue, last[index["01003"]])
    assert rule == "exposure_plus_72h"
    assert end > datetime(2020, 9, 19, tzinfo=UTC)  # the old 96-hour window ended 2020-09-16T03Z


def write_adeck(path, lines):
    with gzip.open(path, "wb") as stream:
        stream.write(("\n".join(lines) + "\n").encode())


def adeck_line(cycle, tech, tau, lat, lon, vmax, rad, radii):
    return (f"AL, 19, {cycle}, 03, {tech}, {tau:3d}, {lat}, {lon}, {vmax:3d}, 1000, TS, {rad:3d}, NEQ, "
            + ", ".join(f"{radius:4d}" for radius in radii))


def test_read_forecasts_keeps_track_beyond_radii_horizon(tmp_path):
    path = tmp_path / "aal192020.dat.gz"
    write_adeck(path, [
        adeck_line("2020091200", "OFCL", 3, "256N", "802W", 30, 34, (0, 0, 0, 0)),
        adeck_line("2020091200", "OFCL", 12, "260N", "815W", 40, 34, (40, 40, 0, 30)),
        adeck_line("2020091200", "OFCL", 72, "305N", "880W", 75, 34, (100, 100, 60, 60)),
        adeck_line("2020091200", "OFCL", 72, "305N", "880W", 75, 50, (40, 40, 20, 20)),
        adeck_line("2020091200", "OFCL", 96, "325N", "870W", 40, 34, (60, 60, 0, 0)),
        adeck_line("2020091200", "OFCL", 120, "345N", "840W", 25, 34, (0, 0, 0, 0)),
        adeck_line("2020091200", "AVNO", 12, "261N", "816W", 45, 34, (50, 50, 0, 0)),
    ])
    forecast, = forecasts.read_forecasts(path)
    assert [point.tau_hours for point in forecast.track] == [3, 12, 72, 96, 120]
    assert forecast.track[-1].latitude == pytest.approx(34.5) and forecast.track[-1].longitude == pytest.approx(-84.0)
    assert [point.max_wind_kt for point in forecast.track] == [30, 40, 75, 40, 25]
    # 2020 publishes 34-kt radii through 72 hours, so the 96-hour radii are not a snapshot.
    assert {(s.tau_hours, s.threshold_kt) for s in forecast.snapshots} == {(12, 34), (72, 34), (72, 50)}


def test_read_forecasts_drops_unpublished_track_positions(tmp_path):
    path = tmp_path / "aal222020.dat.gz"
    write_adeck(path, [
        adeck_line("2020091900", "OFCL", 3, "256N", "802W", 30, 34, (0, 0, 0, 0)),
        adeck_line("2020091900", "OFCL", 12, "260N", "815W", 40, 34, (40, 40, 0, 30)),
        adeck_line("2020091900", "OFCL", 120, "290N", "940W", 50, 34, (0, 0, 0, 0)),
        adeck_line("2020091900", "OFCL", 144, "295N", "950W", 45, 34, (0, 0, 0, 0)),
        adeck_line("2020091900", "OFCL", 168, "300N", "955W", 40, 34, (0, 0, 0, 0)),
    ])
    forecast, = forecasts.read_forecasts(path)
    # NHC's public track ends at 120 hours; the A-deck's 144- and 168-hour positions were never published.
    assert [point.tau_hours for point in forecast.track] == [3, 12, 120]


def test_inconsistent_track_position_is_rejected(tmp_path):
    path = tmp_path / "aal192020.dat.gz"
    write_adeck(path, [
        adeck_line("2020091200", "OFCL", 3, "256N", "802W", 30, 34, (0, 0, 0, 0)),
        adeck_line("2020091200", "OFCL", 12, "260N", "815W", 40, 34, (40, 40, 0, 30)),
        adeck_line("2020091200", "OFCL", 12, "261N", "815W", 40, 50, (10, 10, 0, 0)),
    ])
    with pytest.raises(ValueError, match="Inconsistent"):
        forecasts.read_forecasts(path)


def test_hourly_grid_uses_fractional_last_hour_safely():
    cycle = datetime(2022, 9, 26, tzinfo=UTC)
    track = (TrackPoint(cycle + timedelta(hours=3), 3, -85.0, 27.0, 50),)
    forecast = Forecast("AL092022", cycle, cycle + timedelta(hours=3), "OFCL", (), (), track)
    county = square_county("12001", (-85.0, 27.5), 1_000)
    features = tracks.forecast_track_features(forecast, [county])["12001"]
    assert features["fcst_closest_approach_hours"] == 0.0
    assert features["fcst_forward_speed_kmh"] == 0.0
    assert np.isfinite(features["fcst_closest_approach_km"])


def test_laura_inside_marco_windows_is_flagged(conus):
    """Laura (AL132020) hit Jefferson and Lafourche, which only Marco (AL142020) rostered, inside Marco's windows."""
    from storm_join.build import exposure_periods

    counties, tree, index = conus
    season = tracks.read_best_tracks(BEST_TRACKS, seasons=range(2020, 2021))
    parishes = [index["22051"], index["22057"]]
    exposures = {storm: tracks.exposure_records(fixes, counties, tree, parishes) for storm, fixes in season.items()}
    issue = datetime(2020, 8, 22, 21, tzinfo=UTC)  # Marco's decision
    for parish in parishes:
        marco = [hit.time for hit in exposures["AL142020"][parish] if hit.time >= issue]
        end, rule = tracks.outcome_window_end(issue, marco[-1])
        assert rule == "exposure_plus_72h" and end >= datetime(2020, 8, 28, 8, tzinfo=UTC)
        periods, overlapping = exposure_periods("AL142020", parish, issue, end, exposures)
        assert overlapping == {"AL132020"}
        assert periods == []  # Laura came after the decision and Cristobal long before the background


def test_weak_remnant_does_not_flag_henri_but_leaves_its_background(conus):
    """Fred (AL062021) passed as a 25-knot remnant low just before Henri's decision."""
    from storm_join.build import exposure_periods

    counties, tree, index = conus
    season = tracks.read_best_tracks(BEST_TRACKS, seasons=range(2021, 2022))
    county = index["25027"]  # Worcester, MA
    exposures = {storm: tracks.exposure_records(fixes, counties, tree, [county]) for storm, fixes in season.items()}
    fred = exposures["AL062021"][county]
    assert not any(hit.footprint for hit in fred) and max(hit.max_wind_kt for hit in fred) < 34
    issue = datetime(2021, 8, 20, 21, tzinfo=UTC)  # Henri's decision
    periods, overlapping = exposure_periods("AL082021", county, issue, issue + timedelta(hours=160), exposures)
    assert overlapping == set()
    assert (fred[0].time, fred[-1].time + tracks.POST_EXPOSURE) in periods


def test_hurricane_footprint_keeps_restoration_out_of_the_next_background(conus):
    """Helene's hurricane-force footprint over Pinellas, FL stays out of Milton's background for 14 days."""
    from storm_join.build import HURRICANE_TAIL, exposure_periods

    counties, tree, index = conus
    season = tracks.read_best_tracks(BEST_TRACKS, seasons=range(2024, 2025))
    county = index["12103"]
    exposures = {storm: tracks.exposure_records(fixes, counties, tree, [county]) for storm, fixes in season.items()}
    helene = exposures["AL092024"][county]
    assert any(hit.footprint and hit.max_wind_kt >= 64 for hit in helene)
    issue = datetime(2024, 10, 7, 3, tzinfo=UTC)  # a Milton-like decision
    periods, overlapping = exposure_periods("AL142024", county, issue, issue + timedelta(hours=120), exposures)
    assert (helene[0].time, helene[-1].time + HURRICANE_TAIL) in periods
    assert "AL092024" not in overlapping  # Helene's last strong contact ended days before the decision


def test_restoration_extends_the_exclusion_until_counts_return_to_their_pre_storm_range():
    """The exclusion outlasts its tail while counts stay above the 0.9 quantile of the 28 days before contact."""
    from datetime import date

    from storm_join.build import restoration_end

    contact = datetime(2020, 8, 27, 6, tzinfo=UTC)
    tail = contact + timedelta(days=14)
    reference = {date(2020, 8, 26) - timedelta(days=offset): 10 * (offset % 10) for offset in range(28)}
    restoring = {date(2020, 8, 27) + timedelta(days=offset): 5_000 - 100 * offset for offset in range(30)}
    maxima = reference | restoring
    # The 0.9 quantile of the reference is 90, so the exclusion ends with the first day at or below it.
    maxima[date(2020, 9, 20)] = None  # an unknown day cannot end the exclusion
    maxima[date(2020, 9, 22)] = 80
    issue = datetime(2020, 10, 7, 15, tzinfo=UTC)
    assert restoration_end(maxima, contact, tail, issue) == datetime(2020, 9, 22, tzinfo=UTC)
    del maxima[date(2020, 9, 21)]  # a day without records had nothing out
    assert restoration_end(maxima, contact, tail, issue) == datetime(2020, 9, 21, tzinfo=UTC)
    # Counts already back within range keep the fixed tail, and the exclusion never passes its stop.
    assert restoration_end(reference, contact, tail, issue) == tail
    assert restoration_end(maxima, contact, tail, datetime(2020, 9, 15, tzinfo=UTC)) == datetime(2020, 9, 15, tzinfo=UTC)
    assert restoration_end({}, contact, tail, issue) == tail


def test_laura_restoration_stays_out_of_deltas_background(conus):
    """Laura left most of Calcasieu Parish without power for four weeks, past the 14-day hurricane tail."""
    from storm_join.build import EAGLEI, exposure_periods
    from storm_join.outages import read_county_day_maxima

    counties, tree, index = conus
    season = tracks.read_best_tracks(BEST_TRACKS, seasons=range(2020, 2021))
    parish = index["22019"]
    exposures = {storm: tracks.exposure_records(fixes, counties, tree, [parish]) for storm, fixes in season.items()}
    maxima = read_county_day_maxima(EAGLEI, {"22019"}, [2020])["22019"]
    laura = exposures["AL132020"][parish]
    assert any(hit.footprint and hit.max_wind_kt >= 64 for hit in laura)
    issue = datetime(2020, 10, 7, 15, tzinfo=UTC)  # Delta's decision
    periods, _ = exposure_periods("AL262020", parish, issue, issue + timedelta(hours=134), exposures, maxima)
    # About 103,000 customers were out on 27 August and still 5,315 on 28 September; 1,819 on 29 September is back
    # within the August range (0.9 quantile 1,962), so the exclusion ends then instead of 14 days after Laura.
    assert (laura[0].time, datetime(2020, 9, 29, tzinfo=UTC)) in periods


def test_exposure_times_match_last_exposures(conus):
    counties, tree, index = conus
    sally = tracks.read_best_tracks(BEST_TRACKS, {"AL192020"})["AL192020"]
    issue = datetime(2020, 9, 12, 3, tzinfo=UTC)
    roster = [index["01003"], index["12033"], index["12113"]]
    times = tracks.exposure_times(sally, counties, tree, roster)
    last = tracks.last_exposures(sally, issue, roster, counties, tree)
    assert set(last) == set(times) and all(times[county][-1] == last[county] for county in last)
    assert all(moment.minute == 0 for county_times in times.values() for moment in county_times)
