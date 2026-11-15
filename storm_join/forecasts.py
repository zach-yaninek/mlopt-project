"""Read regularly issued NHC Atlantic forecasts and reconstruct GIS wind radii.

The archived official record is OFCL. If a special advisory replaced a
regular forecast in OFCL, the original is stored in OFCO. A regular cycle
starts at 00, 06, 12, or 18 UTC, with public issuance three hours later.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from gzip import open as gzip_open
from pathlib import Path

from pyproj import Geod, Transformer
from shapely import make_valid
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry


_REGULAR_ISSUE_LEAD = 3
# NHC's public track forecast ends at 120 hours. Some A-decks also hold unpublished OFCL positions at 144 and 168.
_PUBLIC_TRACK_HORIZON = 120
_WIND_THRESHOLDS = (34, 50, 64)
_BEARINGS = tuple(degree + 0.5 for degree in range(360))
# These quadrant arcs match the archived Ian forecast shapefile within 3 m.
_NHC_SPHERE = Geod(a=6_378_100, b=6_378_100)
_PROJECT = Transformer.from_crs(4326, 5070, always_xy=True)


@dataclass(frozen=True, slots=True)
class WindRadii:
    """One ATCF wind threshold and valid time, with NE/SE/SW/NW radii in NM."""

    valid_utc: datetime
    tau_hours: int
    threshold_kt: int
    longitude: float
    latitude: float
    radii_nm: tuple[int, int, int, int]
    max_wind_kt: int


@dataclass(frozen=True, slots=True)
class TrackPoint:
    """One official forecast position and maximum sustained wind."""

    valid_utc: datetime
    tau_hours: int
    longitude: float
    latitude: float
    max_wind_kt: int


@dataclass(frozen=True, slots=True)
class Forecast:
    """One regularly issued advisory, its positive-area wind radii, and its track."""

    storm_id: str
    cycle_utc: datetime
    issued_utc: datetime
    technique: str
    initial_radii: tuple[WindRadii, ...]
    snapshots: tuple[WindRadii, ...]
    track: tuple[TrackPoint, ...] = ()


def _coordinate(field: bytes) -> float:
    """Decode a signed ATCF coordinate, which is given in tenths of a degree."""
    magnitude = int(field[:-1]) / 10
    return -magnitude if field[-1:] in (b"S", b"W") else magnitude


def _public_wind_horizons(season: int) -> dict[int, int]:
    """Map wind thresholds to the maximum published forecast TAU in a season."""
    # NHC verification history: https://www.nhc.noaa.gov/verification/verify2.shtml
    tropical_storm_horizon = 72 if season < 2024 else 120
    hurricane_horizon = 36
    if season >= 2025:
        hurricane_horizon = 72
    elif season >= 2018:
        hurricane_horizon = 48
    return {34: tropical_storm_horizon, 50: tropical_storm_horizon, 64: hurricane_horizon}


def read_forecasts(path: Path) -> list[Forecast]:
    """Load regular advisory cycles, with forecast validity in UTC.

    TAU=3 is the initial state at public issuance. TAU>=12 are forecast
    snapshots, up to the horizon published for each threshold and season.
    Irregular cycles without a regular TAU=3 record are excluded. Zero-radius
    entries do not generate footprints. The track keeps every official
    position and intensity from TAU=3 through TAU=120, including hours beyond
    the wind-radii horizons, because NHC published 120-hour track forecasts in
    every season. Positions at 144 and 168 hours, which some A-decks carry but
    NHC did not publish, are dropped.
    """
    storm_id = path.name[1:9].upper()
    horizons = _public_wind_horizons(int(storm_id[4:]))
    cycles: dict[bytes, dict[bytes, dict[tuple[int, int], tuple[bytes, ...]]]] = {}
    with gzip_open(path, "rb") as source:
        for line in source:
            if b"OFCL" not in line and b"OFCO" not in line:
                continue
            fields = [field.strip() for field in line.split(b",", 17)[:17]]
            technique = fields[4]
            if technique not in (b"OFCL", b"OFCO"):
                continue
            tau = int(fields[5])
            if tau < _REGULAR_ISSUE_LEAD:
                continue
            threshold = int(fields[11])
            if fields[12] != b"NEQ" or threshold not in _WIND_THRESHOLDS:
                raise ValueError(f"Unexpected wind radii format in {path}: {fields!r}")
            deck = cycles.setdefault(fields[2], {}).setdefault(technique, {})
            row = tuple(fields[6:9] + fields[13:17])
            key = (tau, threshold)
            if key in deck and deck[key] != row:
                raise ValueError(f"Conflicting {technique!r} wind radii in {path}: {fields!r}")
            deck[key] = row

    forecasts = []
    for stamp, techniques in sorted(cycles.items()):
        technique = b"OFCO" if b"OFCO" in techniques else b"OFCL"
        deck = techniques[technique]
        if not any(tau == _REGULAR_ISSUE_LEAD for tau, _ in deck):
            continue
        cycle = datetime.strptime(stamp.decode(), "%Y%m%d%H").replace(tzinfo=UTC)
        if cycle.hour % 6:
            raise ValueError(f"Non-synoptic official cycle in {path}: {cycle}")

        positions = {}
        for (tau, _), row in deck.items():
            if positions.setdefault(tau, row[:3]) != row[:3]:
                raise ValueError(f"Inconsistent {technique!r} position or intensity at TAU {tau} in {path}")
        track = tuple(
            TrackPoint(
                valid_utc=cycle + timedelta(hours=tau),
                tau_hours=tau,
                longitude=_coordinate(position[1]),
                latitude=_coordinate(position[0]),
                max_wind_kt=int(position[2]),
            )
            for tau, position in sorted(positions.items())
            if tau <= _PUBLIC_TRACK_HORIZON
        )

        initial_radii = []
        snapshots = []
        for (tau, threshold), row in sorted(deck.items()):
            if tau > horizons[threshold]:
                continue
            northeast, southeast, southwest, northwest = map(int, row[3:])
            radii = (northeast, southeast, southwest, northwest)
            if not any(radii):
                continue
            snapshot = WindRadii(
                valid_utc=cycle + timedelta(hours=tau),
                tau_hours=tau,
                threshold_kt=threshold,
                longitude=_coordinate(row[1]),
                latitude=_coordinate(row[0]),
                radii_nm=radii,
                max_wind_kt=int(row[2]),
            )
            if tau == _REGULAR_ISSUE_LEAD:
                initial_radii.append(snapshot)
            elif tau >= 12:
                snapshots.append(snapshot)
        forecasts.append(Forecast(
            storm_id=storm_id,
            cycle_utc=cycle,
            issued_utc=cycle + timedelta(hours=_REGULAR_ISSUE_LEAD),
            technique=technique.decode(),
            initial_radii=tuple(initial_radii),
            snapshots=tuple(snapshots),
            track=track,
        ))
    return forecasts


def wind_polygon(snapshot: WindRadii) -> BaseGeometry:
    """Construct the NHC GIS-style quadrant footprint in CONUS Albers (5070)."""
    distances = [radius * 1852 for radius in snapshot.radii_nm for _ in range(90)]
    longitude, latitude, _ = _NHC_SPHERE.fwd(
        [snapshot.longitude] * len(_BEARINGS),
        [snapshot.latitude] * len(_BEARINGS),
        _BEARINGS,
        distances,
    )
    x, y = _PROJECT.transform(longitude, latitude)
    polygon = Polygon(zip(x, y))
    return polygon if polygon.is_valid else make_valid(polygon)
