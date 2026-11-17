"""Candidate features C1 (parametric peak wind) and C2 (routine outage propensity) on synthetic and real inputs."""

import csv
import gzip
import math
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pytest
import shapely
from pyproj import Transformer
from shapely.geometry import box

from storm_join import build, candidate_features as cf, tracks
from storm_join.build import County, read_counties
from storm_join.forecasts import Forecast, TrackPoint, WindRadii, read_forecasts
from storm_join.tracks import BestTrackFix


TO_ALBERS = Transformer.from_crs(4326, 5070, always_xy=True)
NM = 1.852
DAY_HEADER = "fips_code,date,records,zero_records,blank_records,max_customers_out,max_total_customers\n"
COVERAGE_HEADER = "quarter_hour_utc,records\n"


def square(fips, x, y, half_meters):
    geometry = box(x - half_meters, y - half_meters, x + half_meters, y + half_meters)
    return County(fips, fips, 1.0, geometry, geometry.area)


def east_of(lon, lat, km, fips, half_meters=500):
    """A small square county whose west edge lies ``km`` due east (in Albers) of the point."""
    x, y = TO_ALBERS.transform(lon, lat)
    return square(fips, x + km * 1000 + half_meters, y, half_meters)


# ---------------------------------------------------------------- C1: parametric peak wind

def stationary_forecast(lon, lat, vmax, radii_nm, taus=(3, 12, 24, 36, 48, 60, 72, 96, 120)):
    """A storm that never moves, with radii (threshold -> NE, SE, SW, NW in NM) published at every TAU."""
    cycle = datetime(2025, 9, 1, tzinfo=UTC)
    track = tuple(TrackPoint(cycle + timedelta(hours=tau), tau, lon, lat, vmax) for tau in taus)
    radii = [WindRadii(cycle + timedelta(hours=tau), tau, threshold, lon, lat, quadrants, vmax)
             for tau in taus for threshold, quadrants in radii_nm.items() if any(quadrants)]
    return Forecast("AL012025", cycle, cycle + timedelta(hours=3), "OFCL",
                    tuple(r for r in radii if r.tau_hours == 3), tuple(r for r in radii if r.tau_hours >= 12), track)


def test_profile_anchors_on_a_stationary_advisory():
    lon, lat = -80.0, 27.0
    r64, r50, r34 = 20 * NM, 45 * NM, 90 * NM
    rm = min(40.0, 0.6 * r64)
    forecast = stationary_forecast(lon, lat, 100, {64: (20,) * 4, 50: (45,) * 4, 34: (90,) * 4})
    distances = {"inside": rm / 2, "rm": rm, "rm_to_r64": (rm + r64) / 2, "r64": r64, "r64_to_r50": (r64 + r50) / 2,
                 "r50": r50, "r34": r34, "twice_r34": 2 * r34, "four_r34": 4 * r34}
    counties = [east_of(lon, lat, km, f"{i:05d}") for i, km in enumerate(distances.values())]
    peaks = cf.parametric_peak_wind(forecast, counties)
    wind = {name: peaks[county.fips] for name, county in zip(distances, counties)}
    assert wind["inside"] == 100 and wind["rm"] == pytest.approx(100)
    assert wind["rm_to_r64"] == pytest.approx(82)  # linear from (Rm, Vmax) to (r64, 64)
    assert wind["r64"] == pytest.approx(64)
    assert wind["r64_to_r50"] == pytest.approx(57)
    assert wind["r50"] == pytest.approx(50)
    assert wind["r34"] == pytest.approx(34)
    assert wind["twice_r34"] == pytest.approx(34 / math.sqrt(2))  # 0.5-power decay beyond r34
    assert wind["four_r34"] == pytest.approx(17)


def test_parametric_wind_anchor_rules():
    # No positive radius: Rm = 40 km, then square-root decay.
    assert cf.parametric_wind(50, 10, (0, 0, 0)) == 50
    assert cf.parametric_wind(50, 160, (0, 0, 0)) == pytest.approx(25)
    # A tropical storm: Rm = min(40, 0.6 x 100) = 40 and one 34-kt anchor.
    assert cf.parametric_wind(45, 70, (0, 0, 100)) == pytest.approx(39.5)
    # A 64-kt radius cannot anchor a profile whose peak is not above 64 kt.
    assert cf.parametric_wind(60, 30, (30, 50, 100)) == pytest.approx(60 + (50 - 60) * (30 - 18) / (50 - 18))
    # A radius not beyond the last anchor is skipped: r50 inside r64.
    assert cf.parametric_wind(70, 9, (10, 8, 50)) == pytest.approx(70 + (64 - 70) * (9 - 4.8) / (10 - 4.8))
    assert cf.parametric_wind(70, 30, (10, 8, 50)) == pytest.approx(64 + (34 - 64) * 20 / 40)


def test_facing_quadrant_picks_the_radii_toward_the_county():
    lon, lat = -80.0, 27.0
    assert cf.facing_quadrant(lon, lat, lon + 1, lat + 1) == 0
    assert cf.facing_quadrant(lon, lat, lon + 1, lat - 1) == 1
    assert cf.facing_quadrant(lon, lat, lon - 1, lat - 1) == 2
    assert cf.facing_quadrant(lon, lat, lon - 1, lat + 1) == 3
    forecast = stationary_forecast(lon, lat, 90, {34: (150, 150, 40, 40), 50: (80, 80, 20, 20)})
    x, y = TO_ALBERS.transform(lon, lat)
    offset = 120_000 / math.sqrt(2)
    northeast = square("00001", x + offset, y + offset, 500)
    southwest = square("00002", x - offset, y - offset, 500)
    peaks = cf.parametric_peak_wind(forecast, [northeast, southwest])
    assert peaks["00001"] > 34 > peaks["00002"]


def forecast_with(winds, published, season=2019):
    """A stationary advisory with intensity {tau: kt} and radii {(tau, threshold): NM in every quadrant}."""
    cycle = datetime(season, 9, 1, tzinfo=UTC)
    track = tuple(TrackPoint(cycle + timedelta(hours=tau), tau, -80.0, 27.0, vmax) for tau, vmax in winds.items())
    radii = tuple(WindRadii(cycle + timedelta(hours=tau), tau, threshold, -80.0, 27.0, (nm,) * 4, winds[tau])
                  for (tau, threshold), nm in published.items())
    return Forecast(f"AL05{season}", cycle, cycle + timedelta(hours=3), "OFCL",
                    tuple(r for r in radii if r.tau_hours == 3), tuple(r for r in radii if r.tau_hours >= 12), track)


def test_radii_knots_horizons_and_intensity_zeroing():
    winds = {3: 70, 12: 70, 24: 60, 36: 60, 48: 55, 60: 55, 72: 45, 96: 40, 120: 30}
    forecast = forecast_with(winds, {
        (3, 64): 20, (12, 64): 20, (24, 64): 10, (36, 64): 10,
        (3, 34): 100, (12, 34): 100, (24, 34): 100, (48, 34): 140, (60, 34): 200, (72, 34): 120, (96, 34): 300})
    hourly = cf.hourly_track(forecast)
    series = cf.radii_series(forecast, hourly.hours, hourly.vmax)
    r64, r34 = series[64][:, 0], series[34][:, 0]
    # The 64-kt radii are zero wherever the hourly intensity is below 64 kt, which is from h = 16.2 on.
    assert np.all(r64[hourly.vmax < 64] == 0) and np.all(r64[hourly.vmax >= 64] > 0) and r64[17] == 0
    assert r64[9] == pytest.approx(20 * NM) and r64[15] == pytest.approx(15 * NM)
    for threshold in (34, 50, 64):
        assert np.all(series[threshold][hourly.vmax < threshold] == 0)
    # TAU 36 is a 34-kt knot without radii (zero) and TAU 60 is a knot; after TAU 72 radii are held, not read.
    assert r34[33] == 0 and r34[57] == pytest.approx(200 * NM)
    assert r34[69] == pytest.approx(120 * NM) and r34[80] == pytest.approx(120 * NM)


def test_hurricane_radii_stop_at_36_hours():
    winds = {3: 100, 12: 100, 24: 100, 36: 100, 48: 100, 72: 90, 96: 70, 120: 50}
    forecast = forecast_with(winds, {(3, 64): 20, (12, 64): 20, (24, 64): 30, (36, 64): 40, (48, 64): 80,
                                     (72, 64): 80}, season=2025)
    hourly = cf.hourly_track(forecast)
    r64 = cf.radii_series(forecast, hourly.hours, hourly.vmax)[64][:, 2]
    assert r64[27] == pytest.approx(35 * NM)
    # Held at the TAU-36 value through TAU 48 and 72, until the intensity falls below 64 kt at h = 100.2.
    held = (hourly.hours >= 33) & (hourly.vmax >= 64)
    assert held.sum() == 68 and r64[held] == pytest.approx(40 * NM)
    assert np.all(r64[hourly.vmax < 64] == 0)


# A hurricane moving north along Florida's east coast, in a 2025 deck (radii published to 120 h; 72 h for 64 kt).
TRACK = {3: ("250N", "800W", 100), 12: ("262N", "802W", 105), 24: ("278N", "805W", 110), 36: ("294N", "808W", 110),
         48: ("310N", "810W", 105), 60: ("325N", "810W", 95), 72: ("340N", "808W", 85), 96: ("365N", "800W", 75),
         120: ("390N", "790W", 60)}
BASE_RADII = {
    **{(tau, 34): (120, 110, 80, 90) for tau in (3, 12, 24, 36, 48, 60, 72)},
    **{(tau, 50): (60, 55, 40, 45) for tau in (3, 12, 24, 36, 48, 60, 72)},
    **{(tau, 64): (30, 25, 20, 25) for tau in (3, 12, 24, 36)},
    (96, 34): (0, 0, 0, 0), (120, 34): (0, 0, 0, 0),
}
LONG_RADII = {(96, 34): (200, 190, 150, 160), (120, 34): (220, 200, 170, 180), (96, 50): (90, 80, 60, 70),
              (120, 50): (80, 70, 50, 60), (48, 64): (60, 55, 45, 50), (60, 64): (50, 45, 40, 45)}


def lon_lat(tau, track=TRACK):
    lat, lon, _ = track[tau]
    return -int(lon[:-1]) / 10, int(lat[:-1]) / 10


def deck_lines(cycle="2025082000", tech="OFCL", radii=BASE_RADII, track=TRACK):
    lines = []
    for (tau, threshold), quadrants in sorted(radii.items()):
        lat, lon, vmax = track[tau]
        lines.append(f"AL, 09, {cycle}, 03, {tech}, {tau:3d}, {lat}, {lon}, {vmax:3d}, 960, HU, {threshold:3d}, NEQ, "
                     + ", ".join(f"{radius:4d}" for radius in quadrants))
    return lines


def write_deck(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as stream:
        stream.write(("\n".join(lines) + "\n").encode())
    return path


def coast_counties():
    """Counties east (+) and west (-) of the track near TAU 36-48 (hurricane radii) and TAU 96-120 (34/50 kt).

    Each county's code is its TAU and its position in the list, so 04801 lies near the TAU-48 position.
    """
    counties = []
    for tau, offsets_km in ((36, (25, 70, 120)), (48, (20, 60, 110, 160, -40, -120)), (96, (50, 150, 300, -100)),
                            (120, (100, 250, -200))):
        x, y = TO_ALBERS.transform(*lon_lat(tau))
        counties += [square(f"{tau:03d}{i:02d}", x + km * 1000, y, 8_000) for i, km in enumerate(offsets_km)]
    return counties


def test_radii_beyond_the_fixed_horizons_never_enter(tmp_path):
    counties = coast_counties()
    base, = read_forecasts(write_deck(tmp_path / "base" / "aal092025.dat.gz", deck_lines()))
    longer, = read_forecasts(write_deck(tmp_path / "long" / "aal092025.dat.gz",
                                        deck_lines(radii={**BASE_RADII, **LONG_RADII})))
    # The 2025 deck publishes these radii, so the reader keeps them; the feature must not read them.
    assert set(LONG_RADII) <= {(s.tau_hours, s.threshold_kt) for s in longer.snapshots}
    assert cf.parametric_peak_wind(longer, counties) == cf.parametric_peak_wind(base, counties)
    # The same radii passed straight in, whatever the season's published horizons, change nothing either.
    extra = tuple(WindRadii(base.cycle_utc + timedelta(hours=tau), tau, threshold, *lon_lat(tau), quadrants, 90)
                  for (tau, threshold), quadrants in LONG_RADII.items())
    assert cf.parametric_peak_wind(replace(base, snapshots=base.snapshots + extra), counties) == \
        cf.parametric_peak_wind(base, counties)
    # They would matter if read: with the 2025 published horizons the peak winds move.
    published = {34: 120, 50: 120, 64: 72}
    _, moved = cf.hourly_county_wind(longer, counties, horizons=published)
    _, fixed = cf.hourly_county_wind(base, counties, horizons=published)
    changed = [fips for fips in moved if abs(moved[fips].max() - fixed[fips].max()) > 1]
    assert any(fips.startswith("048") for fips in changed)
    assert any(fips.startswith(("096", "120")) for fips in changed)


def test_aid_lines_and_later_advisories_do_not_change_the_decision_advisory(tmp_path):
    counties = coast_counties()
    decision = ("2025-08-20T00:00:00Z", "OFCL", "2025-08-20T03:00:00Z")
    shifted = {tau: (lat, f"{int(lon[:-1]) - 15}W", vmax) for tau, (lat, lon, vmax) in TRACK.items()}
    later = deck_lines("2025082006", track=shifted)
    plain = write_deck(tmp_path / "aal092025.dat.gz", deck_lines() + later)
    reference = cf.parametric_peak_wind(cf.decision_advisory(read_forecasts(plain), *decision), counties)

    stronger = {tau: (lat, lon, min(vmax + 40, 160)) for tau, (lat, lon, vmax) in TRACK.items()}
    aids = [line.replace(" OFCL,", f" {tech},") for tech in ("AVNO", "HWRF", "OFCI", "CARQ", "TVCN", "HCCA")
            for line in deck_lines(track=stronger, radii={**BASE_RADII, **LONG_RADII})]
    altered_later = deck_lines("2025082006", track=stronger, radii={**BASE_RADII, **LONG_RADII})
    for name, lines in (("aids", deck_lines() + aids + later), ("later", deck_lines() + altered_later)):
        path = write_deck(tmp_path / name / "aal092025.dat.gz", lines)
        assert cf.parametric_peak_wind(cf.decision_advisory(read_forecasts(path), *decision), counties) == reference
    with pytest.raises(ValueError, match="Expected one OFCO"):
        cf.decision_advisory(read_forecasts(plain), "2025-08-20T00:00:00Z", "OFCO")


def test_a_regular_forecast_replaced_by_a_special_advisory_is_read_from_ofco(tmp_path):
    counties = coast_counties()
    shifted = {tau: (lat, f"{int(lon[:-1]) - 10}W", vmax) for tau, (lat, lon, vmax) in TRACK.items()}
    special = deck_lines(track=shifted)  # the special advisory, archived as OFCL
    original = [line.replace(" OFCL,", " OFCO,") for line in deck_lines()]  # the regular forecast it replaced
    forecasts = read_forecasts(write_deck(tmp_path / "special" / "aal092025.dat.gz", special + original))
    advisory = cf.decision_advisory(forecasts, "2025-08-20T00:00:00Z", "OFCO", "2025-08-20T03:00:00Z")
    regular, = read_forecasts(write_deck(tmp_path / "regular" / "aal092025.dat.gz", deck_lines()))
    assert cf.parametric_peak_wind(advisory, counties) == cf.parametric_peak_wind(regular, counties)
    with pytest.raises(ValueError, match="Expected one OFCL"):
        cf.decision_advisory(forecasts, "2025-08-20T00:00:00Z", "OFCL")


def random_forecast(rng):
    cycle = datetime(2021, 8, 1, tzinfo=UTC)
    taus = (3, 12, 24, 36, 48, 60, 72, 96, 120)
    lon, lat = rng.uniform(-90, -76), rng.uniform(24, 32)
    heading, speed = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.3)
    track, radii = [], []
    for tau in taus:
        position = (lon + speed * tau * math.cos(heading), lat + speed * tau * math.sin(heading))
        vmax = int(rng.uniform(25, 160))
        track.append(TrackPoint(cycle + timedelta(hours=tau), tau, *position, vmax))
        r34 = rng.integers(0, 250, size=4)
        for threshold, quadrants in ((34, r34), (50, r34 // 2), (64, r34 // 4)):
            if vmax >= threshold and any(quadrants):
                radii.append(WindRadii(cycle + timedelta(hours=tau), tau, threshold, *position,
                                       tuple(int(q) for q in quadrants), vmax))
    forecast = Forecast("AL052021", cycle, cycle + timedelta(hours=3), "OFCL",
                        tuple(r for r in radii if r.tau_hours == 3), tuple(r for r in radii if r.tau_hours >= 12),
                        tuple(track))
    counties = []
    for i in range(12):
        x, y = TO_ALBERS.transform(lon + rng.uniform(-6, 6), lat + rng.uniform(-6, 6))
        counties.append(square(f"{i:05d}", x, y, rng.uniform(2_000, 60_000)))
    return forecast, counties


def test_peak_wind_never_exceeds_the_forecast_peak_intensity(tmp_path):
    rng = np.random.default_rng(7)
    cases = [random_forecast(rng) for _ in range(25)]
    base, = read_forecasts(write_deck(tmp_path / "aal092025.dat.gz", deck_lines(radii={**BASE_RADII, **LONG_RADII})))
    cases.append((base, coast_counties()))
    for forecast, counties in cases:
        peak_vmax = max(point.max_wind_kt for point in forecast.track)
        peaks = cf.parametric_peak_wind(forecast, counties)
        assert all(0 < value <= peak_vmax for value in peaks.values())


def test_peak_wind_equals_the_intensity_while_the_centre_is_inside_the_county(tmp_path):
    forecast, = read_forecasts(write_deck(tmp_path / "aal092025.dat.gz", deck_lines()))
    x, y = TO_ALBERS.transform(*lon_lat(24))
    big = square("12001", x, y, 90_000)  # holds the centre for about 6 hours either side of TAU 24 and its 110 kt
    track, winds = cf.hourly_county_wind(forecast, [big])
    inside = shapely.distance(shapely.points(track.x, track.y), big.geometry) == 0
    assert inside.sum() > 10
    assert np.array_equal(winds["12001"][inside], track.vmax[inside])
    assert cf.parametric_peak_wind(forecast, [big])["12001"] == 110


def test_non_finite_peak_wind_is_an_error():
    forecast = stationary_forecast(-80.0, 27.0, 90, {34: (100,) * 4})
    broken = replace(forecast, track=tuple(replace(point, max_wind_kt=float("nan")) for point in forecast.track))
    with pytest.raises(ValueError, match="Non-finite"):
        cf.parametric_peak_wind(broken, [east_of(-80.0, 27.0, 50, "12001")])


@pytest.fixture(scope="module")
def counties():
    return read_counties()


# Prototype values (scratchpad advisory/features.py, column pw_peak_kt_fixedh; county/features_county.py,
# ha_q90_frac and ha_valid_days) for the decision advisories in county_storm.csv.
PROTOTYPE = {
    ("AL142018", "45007"): (35.47, 0.00863186, 360), ("AL142018", "45029"): (43.73, 0.02120623, 357),
    ("AL142018", "45071"): (45.83, 0.00327687, 323), ("AL142018", "13209"): (50.99, 0.00042391, 343),
    ("AL142018", "12045"): (94.2, 0.01032709, 357),
    ("AL052019", "12085"): (37.42, 0.01537977, 361), ("AL052019", "12061"): (41.51, 0.01892989, 361),
    ("AL052019", "12127"): (46.12, 0.00697047, 361),
    ("AL092022", "12061"): (42.91, 0.01824905, 361), ("AL092022", "12127"): (51.82, 0.00870284, 361),
    ("AL092022", "12031"): (60.13, 0.007633, 361), ("AL092022", "12079"): (64.35, 0.01380236, 341),
    ("AL092022", "12075"): (82.4, 0.01628662, 360),
}
DECISIONS = {"AL142018": ("2018-10-08T12:00:00Z", "OFCL", "2018-10-08T15:00:00Z"),
             "AL052019": ("2019-09-01T00:00:00Z", "OFCL", "2019-09-01T03:00:00Z"),
             "AL092022": ("2022-09-26T00:00:00Z", "OFCL", "2022-09-26T03:00:00Z")}


def test_port_matches_the_prototype_peak_wind(counties):
    rows = [{"storm_id": storm_id, "fips_code": fips, "decision_cycle_utc": DECISIONS[storm_id][0],
             "decision_technique": DECISIONS[storm_id][1], "decision_issued_utc": DECISIONS[storm_id][2]}
            for storm_id, fips in PROTOTYPE]
    peaks = cf.peak_winds(rows, counties)
    for key, (pw, _, _) in PROTOTYPE.items():
        assert abs(peaks[key] - pw) <= 0.01, key
        assert round(peaks[key], 2) == pw, key
    for storm_id, decision in DECISIONS.items():
        deck = next(path for path in build.adeck_paths() if path.name[1:9].upper() == storm_id)
        advisory = cf.decision_advisory(read_forecasts(deck), *decision)
        peak_vmax = max(point.max_wind_kt for point in advisory.track)
        assert all(peaks[key] <= peak_vmax for key in PROTOTYPE if key[0] == storm_id)


def test_port_matches_the_prototype_outage_quantile(counties):
    wanted = set(PROTOTYPE)
    rows = [row for row in cf.read_roster(build.OUTPUTS / "county_storm.csv")
            if (row["storm_id"], row["fips_code"]) in wanted]
    assert len(rows) == len(wanted)
    best_tracks = tracks.read_best_tracks(build.BEST_TRACKS, storm_ids=set(DECISIONS))
    history = cf.daily_outage_q90(rows, build.EAGLEI, best_tracks, counties)
    for key, (_, q90, valid_days) in PROTOTYPE.items():
        assert abs(history[key]["ha_q90_frac"] - q90) <= 1e-8, key
        assert history[key]["ha_valid_days"] == valid_days and history[key]["ha_filled"] == 0, key


# ---------------------------------------------------------------- C2: routine outage propensity

ISSUE = datetime(2015, 6, 10, 3, tzinfo=UTC)
D = ISSUE.date()
GAP_DAY, SILENT_DAY, UNKNOWN_DAY = date(2015, 3, 10), date(2015, 4, 2), date(2015, 2, 20)


def days_between(first, last):
    return [first + timedelta(days=k) for k in range((last - first).days + 1)]


def coverage_totals(last=date(2016, 7, 31)):
    """1,000 nationwide records a day from the data start, with one collapsed day and one silent day."""
    totals = {day: 1_000 for day in days_between(date(2014, 11, 1), last)}
    totals[GAP_DAY] = 300  # under half the median of the 28 days before
    totals[SILENT_DAY] = 0  # no record anywhere that day
    return totals


def county_series(first=date(2014, 10, 20), last=D + timedelta(days=30)):
    """Distinct daily maxima on most days, no record every seventh day and on D - 4, and blank counts once."""
    series = {}
    for k, day in enumerate(days_between(first, last)):
        if k % 7 and day != D - timedelta(days=4):
            series[day] = 1 + (k * 7919) % 1000
    series[first] = 50_000  # before 2014-11-01: never enters
    series[GAP_DAY] = series[SILENT_DAY] = 60_000  # dropped with their dates
    series[UNKNOWN_DAY] = None  # the day's records carry no valid count
    return series


def write_eaglei(directory, maxima, coverage, years):
    directory.mkdir(parents=True, exist_ok=True)
    for year in years:
        with gzip.open(directory / f"county_day_{year}.csv.gz", "wt") as stream:
            stream.write(DAY_HEADER)
            for fips, by_date in sorted(maxima.items()):
                for day, value in sorted(by_date.items()):
                    if day.year == year:
                        known = "" if value is None else value
                        stream.write(f"{fips},{day.isoformat()},2,0,{int(value is None) * 2},{known},\n")
        with gzip.open(directory / f"coverage_{year}.csv.gz", "wt") as stream:
            stream.write(COVERAGE_HEADER)
            for day, total in sorted(coverage.items()):
                if day.year == year and total:
                    stream.write(f"{day.isoformat()} 00:00,{total}\n")
    return directory


FLORIDA = (-80.0, 27.0)


def q90_rows(directory, maxima, issue=ISSUE, customers=2_000, fixes=(), coverage=None, years=(2014, 2015)):
    """Run daily_outage_q90 for one storm over the counties in ``maxima``, all near FLORIDA."""
    write_eaglei(directory, maxima, coverage or coverage_totals(), years)
    x, y = TO_ALBERS.transform(*FLORIDA)
    counties = [square(fips, x + 30_000 * i, y, 5_000) for i, fips in enumerate(sorted(maxima))]
    rows = [{"storm_id": "AL012015", "fips_code": fips, "decision_issued_utc": build.utc(issue),
             "customers_served": customers} for fips in sorted(maxima)]
    return cf.daily_outage_q90(rows, directory, {"AL012015": list(fixes)}, counties)


def expected(series, start, last, dropped, customers=2_000):
    values = [series.get(day, 0) for day in days_between(start, last) if day not in dropped]
    values = [value for value in values if value is not None]
    return float(np.quantile(np.asarray(values) / customers, 0.9)), len(values)


def test_window_runs_from_the_data_start_to_four_days_before_the_decision(tmp_path):
    series = county_series()
    result = q90_rows(tmp_path, {"12001": series})["AL012015", "12001"]
    q90, valid = expected(series, date(2014, 11, 1), D - timedelta(days=4), {GAP_DAY, SILENT_DAY})
    assert result["ha_q90_frac"] == pytest.approx(q90, abs=1e-15) and result["ha_filled"] == 0
    # 218 days from 2014-11-01 to 2015-06-06, less the two nationwide gaps and the unknown day. The days
    # without records (every seventh day and D - 4) count as zeros among the 215.
    assert result["ha_valid_days"] == valid == 218 - 3
    without_records = [day for day in days_between(date(2014, 11, 1), D - timedelta(days=4)) if day not in series]
    assert len(without_records) == 32
    # Outages before 2014-11-01 never enter, however large.
    october = {**series, **{day: 90_000 for day in days_between(date(2014, 10, 21), date(2014, 10, 31))}}
    assert q90_rows(tmp_path / "october", {"12001": october})["AL012015", "12001"] == result


@pytest.mark.parametrize("offset", [-3, -2, -1, 0, 1, 2, 10])
def test_outages_from_three_days_before_the_decision_on_are_ignored(tmp_path, offset):
    series = county_series()
    base = q90_rows(tmp_path / "base", {"12001": series})["AL012015", "12001"]
    injected = q90_rows(tmp_path / "injected", {"12001": {**series, D + timedelta(days=offset): 90_000}})
    assert injected["AL012015", "12001"] == base


def test_an_outage_four_days_before_the_decision_counts(tmp_path):
    series = county_series()
    base = q90_rows(tmp_path / "base", {"12001": series})["AL012015", "12001"]
    injected = q90_rows(tmp_path / "injected", {"12001": {**series, D - timedelta(days=4): 90_000}})
    injected = injected["AL012015", "12001"]
    assert injected["ha_valid_days"] == base["ha_valid_days"]  # D - 4 was already a zero day
    assert injected["ha_q90_frac"] > base["ha_q90_frac"]


def test_window_starts_at_the_first_record(tmp_path):
    first = date(2015, 1, 15)
    late = {day: value for day, value in county_series().items() if day >= first}
    early = county_series()
    results = q90_rows(tmp_path, {"12001": early, "12003": late})
    q90, valid = expected(late, first, D - timedelta(days=4), {GAP_DAY, SILENT_DAY})
    assert results["AL012015", "12003"]["ha_valid_days"] == valid < results["AL012015", "12001"]["ha_valid_days"]
    assert results["AL012015", "12003"]["ha_q90_frac"] == pytest.approx(q90, abs=1e-15)
    # A county whose records begin inside the 3-day guard has no valid day and is left for the fit-time fill.
    guarded = q90_rows(tmp_path / "guarded", {"12005": {D - timedelta(days=2): 5}})["AL012015", "12005"]
    assert guarded == {"ha_q90_frac": None, "ha_valid_days": 0, "ha_filled": 1, "own_exposure_start": None}


def test_window_reaches_back_365_days(tmp_path):
    issue = datetime(2016, 6, 10, 3, tzinfo=UTC)
    start = issue.date() - timedelta(days=365)
    assert start == date(2015, 6, 11)
    series = {day: 1 + (k * 7919) % 1000 for k, day in enumerate(days_between(date(2014, 11, 1), issue.date()))}
    series[start] = 0
    years = (2014, 2015, 2016)
    base = q90_rows(tmp_path / "base", {"12001": series}, issue, years=years)["AL012015", "12001"]
    q90, valid = expected(series, start, issue.date() - timedelta(days=4), set())
    assert base["ha_valid_days"] == valid == 362 and base["ha_q90_frac"] == pytest.approx(q90, abs=1e-15)
    before = q90_rows(tmp_path / "before", {"12001": {**series, start - timedelta(days=1): 90_000}}, issue,
                      years=years)["AL012015", "12001"]
    assert before == base
    inside = q90_rows(tmp_path / "inside", {"12001": {**series, start: 90_000}}, issue, years=years)
    assert inside["AL012015", "12001"]["ha_q90_frac"] > base["ha_q90_frac"]


@pytest.mark.parametrize("customers", [0, "", -5])
def test_fill_without_positive_customers(tmp_path, customers):
    result = q90_rows(tmp_path, {"12001": county_series()}, customers=customers)["AL012015", "12001"]
    assert result["ha_q90_frac"] is None and result["ha_filled"] == 1 and result["ha_valid_days"] == 215


def test_fill_without_any_record_before_the_decision(tmp_path):
    result = q90_rows(tmp_path, {"12001": {D + timedelta(days=1): 7}})["AL012015", "12001"]
    assert result == {"ha_q90_frac": None, "ha_valid_days": 0, "ha_filled": 1, "own_exposure_start": None}


def fix(moment, lon, lat=27.0):
    return BestTrackFix(moment, lon, lat, None, 50.0)


def at(offset_days, hour=0):
    return datetime.combine(D + timedelta(days=offset_days), datetime.min.time(), UTC) + timedelta(hours=hour)


def test_own_exposure_before_issue_drops_its_days(tmp_path):
    # The storm crosses the county six days before the decision, then leaves; fixes after issue return to it.
    before = [fix(at(-8), -70.0), fix(at(-6, 6), -80.0), fix(at(-6, 12), -80.0), fix(at(-5), -70.0),
              fix(at(0), -60.0, 32.0)]
    after = [fix(at(0, 6), -80.0), fix(at(1), -80.5)]
    series = {**county_series(), D - timedelta(days=5): 90_000}
    quiet = q90_rows(tmp_path / "quiet", {"12001": series})["AL012015", "12001"]
    crossed = q90_rows(tmp_path / "crossed", {"12001": series}, fixes=before + after)["AL012015", "12001"]
    assert crossed["own_exposure_start"].date() == D - timedelta(days=6)
    # Dates D - 6 to D are touched by [first exposure, issue); D - 6, D - 5 (and its outage) and D - 4 leave.
    q90, valid = expected(series, date(2014, 11, 1), D - timedelta(days=7), {GAP_DAY, SILENT_DAY})
    assert crossed["ha_valid_days"] == valid == quiet["ha_valid_days"] - 3
    assert crossed["ha_q90_frac"] == pytest.approx(q90, abs=1e-15)
    assert crossed["ha_q90_frac"] != quiet["ha_q90_frac"]
    # Fixes at or after issue never enter.
    moved = q90_rows(tmp_path / "moved", {"12001": series}, fixes=before + [fix(at(0, 3), -75.0)])
    assert moved["AL012015", "12001"] == crossed


def test_fixes_after_issue_cannot_create_exposure_before_it(tmp_path):
    # Interpolating to the 06Z fix would put the centre within 100 km at 01Z and 02Z, before the 03Z issue.
    fixes = [fix(at(-1), -84.0), fix(at(0), -81.5), fix(at(0, 3), -80.0), fix(at(0, 6), -78.5)]
    result = q90_rows(tmp_path, {"12001": county_series()}, fixes=fixes)["AL012015", "12001"]
    assert result["own_exposure_start"] is None


def test_nationwide_gap_days():
    totals = {date(2020, 1, 1) + timedelta(days=k): 1_000 for k in range(60)}
    totals[date(2020, 1, 1)] = 10  # the first day has nothing before it, so it is never a gap
    totals[date(2020, 1, 31)] = 499
    totals[date(2020, 2, 1)] = 500
    for k in range(40, 50):
        totals[date(2020, 1, 1) + timedelta(days=k)] = 0  # silent days inside the span
    totals[date(2020, 2, 20)] = 400  # its reference is the positive totals of the 28 days before
    coverage = {}
    for day, total in totals.items():
        if total:
            slot = int(datetime.combine(day, datetime.min.time(), UTC).timestamp()) // 900
            coverage[slot], coverage[slot + 50] = total - total // 2, total // 2  # two quarter hours a day
    gaps = cf.nationwide_gap_days(coverage)
    silent = {date(2020, 1, 1) + timedelta(days=k) for k in range(40, 50)}
    assert gaps == {date(2020, 1, 31), date(2020, 2, 20)} | silent


# ---------------------------------------------------------------- the table

def test_roster_reader_keeps_no_outcome_column(county_storm_csv):
    rows = cf.read_roster(county_storm_csv)
    assert rows and all(tuple(row) == cf.ROSTER_COLUMNS for row in rows)
    outcome = ("peak", "background", "customers_out", "window", "feed_gap", "censored", "intervals", "exposed",
               "baseline", "first_peak", "overlapping", "record_days", "tracked")
    assert not [column for column in cf.ROSTER_COLUMNS if any(word in column for word in outcome)]


def test_table_leaves_filled_values_empty(tmp_path):
    rows = [{"storm_id": "AL012015", "fips_code": "12001"}, {"storm_id": "AL012015", "fips_code": "12003"}]
    peaks = {("AL012015", "12001"): 64.123456, ("AL012015", "12003"): 34.0}
    history = {("AL012015", "12001"): {"ha_q90_frac": 0.0123456789, "ha_valid_days": 300, "ha_filled": 0},
               ("AL012015", "12003"): {"ha_q90_frac": None, "ha_valid_days": 0, "ha_filled": 1}}
    path = tmp_path / "candidate_features.csv"
    cf.write_features(path, cf.feature_rows(rows, peaks, history))
    with path.open(newline="") as stream:
        written = list(csv.DictReader(stream))
    assert list(written[0]) == list(cf.COLUMNS)
    assert written[0] == {"storm_id": "AL012015", "fips_code": "12001", "pw_peak_kt": "64.12",
                          "ha_q90_frac": "0.01234568", "ha_valid_days": "300", "ha_filled": "0"}
    assert written[1]["ha_q90_frac"] == "" and written[1]["ha_filled"] == "1"
    assert [p.name for p in tmp_path.iterdir()] == ["candidate_features.csv"]
