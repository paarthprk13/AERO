"""
══════════════════════════════════════════════════════════════════
  EV Route Planner v4 — Practical Multi-Stop Charging
══════════════════════════════════════════════════════════════════
  Free APIs (NO keys needed):
    • Nominatim        — geocoding
    • OSRM             — real road routes
    • Open-Meteo       — live weather
    • Open Elevation   — real altitude
    • Overpass (OSM)   — real EV charging stations
══════════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
import requests
import folium
import random
import warnings
import os
import webbrowser
import math
import time
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from deap import base, creator, tools, algorithms

warnings.filterwarnings('ignore')
np.random.seed(42)
random.seed(42)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
GRAVITY    = 9.81
AIR_DENSITY = 1.225

# ══════════════════════════════════════════════════════════════
# EV PRESETS — Real cars with real specs
# ══════════════════════════════════════════════════════════════
EV_PRESETS = {
    '1': {'name': 'Tata Nexon EV (Long Range)',  'battery': 40.5, 'mass': 1610,
           'cd': 0.32, 'area': 2.34, 'cr': 0.012, 'eff': 0.87, 'regen': 0.60,
           'wh_km': 155},
    '2': {'name': 'MG ZS EV',                     'battery': 50.3, 'mass': 1580,
           'cd': 0.33, 'area': 2.40, 'cr': 0.011, 'eff': 0.88, 'regen': 0.62,
           'wh_km': 160},
    '3': {'name': 'Hyundai Kona Electric',         'battery': 64.0, 'mass': 1685,
           'cd': 0.29, 'area': 2.30, 'cr': 0.010, 'eff': 0.90, 'regen': 0.65,
           'wh_km': 152},
    '4': {'name': 'Tesla Model 3 (Standard)',      'battery': 60.0, 'mass': 1760,
           'cd': 0.23, 'area': 2.22, 'cr': 0.009, 'eff': 0.92, 'regen': 0.70,
           'wh_km': 145},
    '5': {'name': 'BYD Atto 3',                    'battery': 60.5, 'mass': 1750,
           'cd': 0.29, 'area': 2.36, 'cr': 0.011, 'eff': 0.89, 'regen': 0.63,
           'wh_km': 158},
}
CHARGE_RATE_KW = 50.0   # DC fast charger default


# ══════════════════════════════════════════════════════════════
# GEOCODING (Nominatim)
# ══════════════════════════════════════════════════════════════
def geocode(place):
    try:
        resp = requests.get("https://nominatim.openstreetmap.org/search",
                            params={'q': place, 'format': 'json', 'limit': 1},
                            headers={'User-Agent': 'EVRoutePlanner/4.0'}, timeout=10)
        if resp.status_code == 200 and resp.json():
            d = resp.json()[0]
            return float(d['lat']), float(d['lon']), d.get('display_name', place).split(',')[0]
    except Exception:
        pass
    return None, None, None


# ══════════════════════════════════════════════════════════════
# LIVE WEATHER (Open-Meteo)
# ══════════════════════════════════════════════════════════════
def fetch_weather(lat, lon):
    try:
        resp = requests.get("https://api.open-meteo.com/v1/forecast",
                            params={'latitude': lat, 'longitude': lon,
                                    'current': 'temperature_2m,wind_speed_10m,wind_direction_10m'},
                            timeout=10)
        if resp.status_code == 200:
            c = resp.json()['current']
            return {'temp_c': c['temperature_2m'], 'wind_kmh': c['wind_speed_10m'],
                    'wind_dir': c['wind_direction_10m']}
    except Exception:
        pass
    return {'temp_c': 25.0, 'wind_kmh': 0.0, 'wind_dir': 0}


# ══════════════════════════════════════════════════════════════
# REAL ELEVATION (Open Elevation)
# ══════════════════════════════════════════════════════════════
def fetch_elevation(geometry, n_samples=10):
    if not geometry:
        return []
    step = max(1, len(geometry) // n_samples)
    pts = geometry[::step][:12]
    locs = '|'.join(f"{p[1]},{p[0]}" for p in pts)
    try:
        resp = requests.get(f"https://api.open-elevation.com/api/v1/lookup?locations={locs}",
                            timeout=15)
        if resp.status_code == 200:
            return [(r['latitude'], r['longitude'], r['elevation'])
                    for r in resp.json().get('results', [])]
    except Exception:
        pass
    return []


def calc_elevation_energy(profile, mass, eff, regen_eff):
    if len(profile) < 2:
        return 0, 0, 0
    climb = descent = 0
    for i in range(1, len(profile)):
        d = profile[i][2] - profile[i-1][2]
        if d > 0: climb += d
        else: descent += abs(d)
    e_climb = (mass * GRAVITY * climb) / (eff * 3.6e6)
    e_regen = (mass * GRAVITY * descent * regen_eff) / 3.6e6
    return climb, descent, e_climb - e_regen


# ══════════════════════════════════════════════════════════════
# HAVERSINE
# ══════════════════════════════════════════════════════════════
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat, dlon = math.radians(lat2-lat1), math.radians(lon2-lon1)
    a = (math.sin(dlat/2)**2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon/2)**2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))


# ══════════════════════════════════════════════════════════════
# CHARGING STATIONS (Overpass — single bounding-box query)
# ══════════════════════════════════════════════════════════════
def find_stations_along_route(geometry, s_lat, s_lon, e_lat, e_lon, buffer=0.3):
    """
    Finds all EV charging stations in the corridor between start and end
    using a SINGLE Overpass API call (avoids rate limiting).
    Uses a bounding box with buffer around the route endpoints.
    Falls back to wider search if nothing found.
    """
    for attempt_buffer in [buffer, buffer * 2, buffer * 3]:
        min_lat = min(s_lat, e_lat) - attempt_buffer
        max_lat = max(s_lat, e_lat) + attempt_buffer
        min_lon = min(s_lon, e_lon) - attempt_buffer
        max_lon = max(s_lon, e_lon) + attempt_buffer

        query = (f'[out:json][timeout:15];'
                 f'node[amenity=charging_station]'
                 f'({min_lat},{min_lon},{max_lat},{max_lon});out body;')
        try:
            resp = requests.get("https://overpass-api.de/api/interpreter",
                                params={'data': query}, timeout=20)
            if resp.status_code == 200:
                elements = resp.json().get('elements', [])
                if elements:
                    stations = []
                    seen = set()
                    for el in elements:
                        sid = el['id']
                        if sid not in seen:
                            seen.add(sid)
                            tags = el.get('tags', {})
                            stations.append({
                                'id':   sid,
                                'lat':  el['lat'],
                                'lon':  el['lon'],
                                'name': tags.get('name', tags.get('operator', 'EV Charging Station')),
                                'operator': tags.get('operator', 'Unknown'),
                            })
                    if stations:
                        return stations
        except Exception:
            pass
        time.sleep(1)  # wait before retry with wider box

    return []


# ══════════════════════════════════════════════════════════════
# OSRM ROUTE HELPER
# ══════════════════════════════════════════════════════════════
def get_route(from_lat, from_lon, to_lat, to_lon):
    url = (f"http://router.project-osrm.org/route/v1/driving/"
           f"{from_lon},{from_lat};{to_lon},{to_lat}"
           f"?overview=full&geometries=geojson")
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200 and resp.json().get('code') == 'Ok':
            rd = resp.json()['routes'][0]
            d = rd['distance'] / 1000
            t = rd['duration'] / 60
            return {'distance': d, 'duration': t,
                    'speed': d / (t / 60) if t > 0 else 40,
                    'geometry': rd['geometry']['coordinates']}
    except Exception:
        pass
    return None


def fetch_routes(s_lat, s_lon, e_lat, e_lon, n_vars=20, congestion=0):
    """Fetches multiple route variations."""
    print(f"  Fetching route variations from OSRM...")
    routes = []

    # Direct + alternatives
    url = (f"http://router.project-osrm.org/route/v1/driving/"
           f"{s_lon},{s_lat};{e_lon},{e_lat}"
           f"?overview=full&geometries=geojson&alternatives=true")
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200 and resp.json().get('code') == 'Ok':
            for rd in resp.json()['routes']:
                d = rd['distance'] / 1000
                t = rd['duration'] / 60
                s = d / (t/60) if t > 0 else 40
                routes.append({'distance': d, 'duration': t, 'speed': s,
                               'congestion': congestion,
                               'geometry': rd['geometry']['coordinates']})
    except Exception:
        pass

    # Variations
    for _ in range(n_vars):
        mid_lon = (s_lon+e_lon)/2 + np.random.uniform(-0.05, 0.05)
        mid_lat = (s_lat+e_lat)/2 + np.random.uniform(-0.05, 0.05)
        url = (f"http://router.project-osrm.org/route/v1/driving/"
               f"{s_lon},{s_lat};{mid_lon},{mid_lat};{e_lon},{e_lat}"
               f"?overview=full&geometries=geojson")
        try:
            resp = requests.get(url, timeout=10)
            if resp.status_code == 200 and resp.json().get('code') == 'Ok':
                rd = resp.json()['routes'][0]
                d = rd['distance'] / 1000
                t = rd['duration'] / 60
                s = d / (t/60) if t > 0 else 40
                c = congestion
                if s < 30: c = max(c, 2)
                elif s < 50: c = max(c, 1)
                routes.append({'distance': d, 'duration': t, 'speed': s,
                               'congestion': c,
                               'geometry': rd['geometry']['coordinates']})
        except Exception:
            continue

    print(f"  ✓ Fetched {len(routes)} routes")
    return routes


# ══════════════════════════════════════════════════════════════
# TRAFFIC ESTIMATION
# ══════════════════════════════════════════════════════════════
def estimate_congestion(hour):
    if 8 <= hour <= 10 or 17 <= hour <= 20:
        return 2, "Heavy (Rush Hour)"
    elif 7 <= hour <= 11 or 16 <= hour <= 21:
        return 1, "Moderate"
    else:
        return 0, "Free Flow"


# ══════════════════════════════════════════════════════════════
# ML MODELS
# ══════════════════════════════════════════════════════════════
def gen_data(n=1500):
    speeds = np.random.uniform(15, 120, n)
    dists  = np.random.uniform(2, 80, n)
    hours  = np.random.randint(0, 24, n)
    cong   = np.where(speeds > 80, 0, np.where(speeds > 40, 1, 2))
    bt     = (dists / speeds) * 60
    delay  = np.where(cong==2, np.random.uniform(5,15,n),
             np.where(cong==1, np.random.uniform(2,7,n), 0))
    times  = np.abs(bt + delay + np.random.normal(0, 2, n))
    traffic = pd.DataFrame({'distance': dists, 'speed': speeds, 'hour': hours,
                            'congestion': cong, 'travel_time': times})
    soc = np.random.uniform(5, 95, n)
    cc  = np.where(soc > 70, 0, np.where(soc > 30, 1, 2))
    charge = pd.DataFrame({'start_soc': soc, 'hour': hours, 'charge_class': cc})
    return traffic, charge


class MLModels:
    def __init__(self):
        self.rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
        self.rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
        self.knn    = KNeighborsClassifier(n_neighbors=7)

    def train(self, traffic, charge):
        X, y = traffic[['distance','speed','congestion']].values, traffic['travel_time'].values
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        self.rf_reg.fit(Xtr, ytr)
        r2 = r2_score(yte, self.rf_reg.predict(Xte))

        X, y = traffic[['hour','distance']].values, traffic['congestion'].values
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        self.rf_clf.fit(Xtr, ytr)

        X, y = charge[['start_soc','hour']].values, charge['charge_class'].values
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
        self.knn.fit(Xtr, ytr)
        kacc = accuracy_score(yte, self.knn.predict(Xte))

        print(f"  ✓ RF Regressor R² = {r2:.4f}")
        print(f"  ✓ KNN Accuracy = {kacc*100:.1f}%")


# ══════════════════════════════════════════════════════════════
# CALIBRATED ENERGY MODEL
# ══════════════════════════════════════════════════════════════
def calc_energy(dist_km, speed_kmh, congestion, weather, ev, elev_energy=0.0):
    """
    Calibrated against real-world EV data.
    Uses the EV's known Wh/km as the anchor, then adjusts for conditions.
    """
    base_wh_km = ev['wh_km']  # manufacturer-calibrated base consumption

    # ── Condition adjustments (multiplicative) ──
    # Speed: EVs are most efficient at 60-80 km/h.
    #   Below 40: stop-and-go inefficiency
    #   Above 100: aero drag dominates
    if speed_kmh < 30:
        speed_factor = 1.25
    elif speed_kmh < 50:
        speed_factor = 1.10
    elif speed_kmh <= 90:
        speed_factor = 1.00  # sweet spot
    elif speed_kmh <= 110:
        speed_factor = 1.12
    else:
        speed_factor = 1.25

    # Traffic
    traffic_factor = {0: 1.00, 1: 1.10, 2: 1.25}.get(congestion, 1.0)

    # Wind (headwind adds ~3-8% per 10 km/h of wind)
    wind_factor = 1.0 + (weather['wind_kmh'] * 0.004)

    # Temperature (HVAC)
    temp = weather['temp_c']
    if temp < 5:     temp_factor = 1.30   # heavy heating
    elif temp < 15:  temp_factor = 1.12
    elif temp > 40:  temp_factor = 1.20   # heavy AC
    elif temp > 30:  temp_factor = 1.10
    else:            temp_factor = 1.00

    # Calculate
    effective_wh_km = base_wh_km * speed_factor * traffic_factor * wind_factor * temp_factor
    E_flat = (effective_wh_km * dist_km) / 1000  # convert Wh to kWh

    # Add elevation energy
    E_total = E_flat + elev_energy

    return max(E_total, 0.05)


def estimate_range_km(available_kwh, ev, weather, congestion):
    """Estimates how far the EV can go on current battery."""
    base_wh_km = ev['wh_km']
    traffic_factor = {0: 1.00, 1: 1.10, 2: 1.25}.get(congestion, 1.0)
    wind_factor = 1.0 + (weather['wind_kmh'] * 0.004)
    temp = weather['temp_c']
    if temp < 5:     temp_factor = 1.30
    elif temp < 15:  temp_factor = 1.12
    elif temp > 40:  temp_factor = 1.20
    elif temp > 30:  temp_factor = 1.10
    else:            temp_factor = 1.00

    effective_wh_km = base_wh_km * traffic_factor * wind_factor * temp_factor
    return (available_kwh * 1000) / effective_wh_km  # km


# ══════════════════════════════════════════════════════════════
# NSGA-II OPTIMISER
# ══════════════════════════════════════════════════════════════
if "FitnessMin" not in creator.__dict__:
    creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0))
if "Individual" not in creator.__dict__:
    creator.create("Individual", list, fitness=creator.FitnessMin)


def optimise(models, routes, available_kwh, weather, ev, elev_data):
    metrics = []
    for i, r in enumerate(routes):
        t = models.rf_reg.predict([[r['distance'], r['speed'], r['congestion']]])[0]
        ee = elev_data[i]['net_energy'] if i < len(elev_data) else 0.0
        e = calc_energy(r['distance'], r['speed'], r['congestion'], weather, ev, ee)
        metrics.append((t, e))

    tb = base.Toolbox()
    tb.register("attr", random.randint, 0, len(routes)-1)
    tb.register("individual", tools.initRepeat, creator.Individual, tb.attr, n=1)
    tb.register("population", tools.initRepeat, list, tb.individual)

    def evaluate(ind):
        idx = max(0, min(int(ind[0]), len(routes)-1))
        t, e = metrics[idx]
        if e > available_kwh * 0.90:  # 10% safety reserve
            return (1e6, 1e6)
        return (t, e)

    tb.register("evaluate", evaluate)
    tb.register("mate",   tools.cxSimulatedBinaryBounded, low=0, up=len(routes)-1, eta=20.0)
    tb.register("mutate", tools.mutPolynomialBounded,     low=0, up=len(routes)-1, eta=20.0, indpb=0.1)
    tb.register("select", tools.selNSGA2)

    pop = tb.population(n=100)
    hof = tools.ParetoFront()
    for ind in pop:
        ind.fitness.values = tb.evaluate(ind)
    hof.update(pop)

    for gen in range(50):
        offspring = algorithms.varOr(pop, tb, lambda_=100, cxpb=0.7, mutpb=0.2)
        for ind in offspring:
            if not ind.fitness.valid:
                ind.fitness.values = tb.evaluate(ind)
        pop = tb.select(pop + offspring, k=100)
        hof.update(pop)
        print(f"    Gen {gen+1:2d}/50", end='\r')
    print()

    results = []
    seen = set()
    for ind in hof:
        if ind.fitness.values[0] >= 1e6:
            continue
        idx = max(0, min(int(ind[0]), len(routes)-1))
        if idx not in seen:
            seen.add(idx)
            results.append({
                'index': idx, 'route': routes[idx],
                'time': ind.fitness.values[0], 'energy': ind.fitness.values[1],
                'elev': elev_data[idx] if idx < len(elev_data) else None
            })
    results.sort(key=lambda x: x['time'])
    return results, metrics


# ══════════════════════════════════════════════════════════════
# MULTI-STOP CHARGING PLANNER
# ══════════════════════════════════════════════════════════════
def plan_multi_stop_route(s_lat, s_lon, e_lat, e_lon, available_kwh,
                          weather, ev, congestion, best_route):
    """
    Plans a multi-leg route with multiple charging stops.
    Iteratively: drive as far as safe → find nearest reachable station → charge → repeat.
    """
    print("\n  🔍 Searching for charging stations along the route...")
    stations = find_stations_along_route(best_route['geometry'],
                                         s_lat, s_lon, e_lat, e_lon)

    if not stations:
        return None

    print(f"  ✓ Found {len(stations)} charging stations along the route")
    for i, st in enumerate(stations):
        d = haversine(s_lat, s_lon, st['lat'], st['lon'])
        print(f"    {i+1}. {st['name']} ({d:.0f} km from start)")

    # Sort stations by distance from start
    for st in stations:
        st['dist_from_start'] = haversine(s_lat, s_lon, st['lat'], st['lon'])
    stations.sort(key=lambda s: s['dist_from_start'])

    # ── Iterative leg planning ──
    legs = []
    current_lat, current_lon = s_lat, s_lon
    current_kwh = available_kwh
    total_charge_time = 0
    visited_stations = set()
    max_legs = 10

    for leg_num in range(max_legs):
        # Can we reach the destination directly?
        time.sleep(0.3)
        direct = get_route(current_lat, current_lon, e_lat, e_lon)
        if direct:
            e_direct = calc_energy(direct['distance'], direct['speed'], congestion, weather, ev)
            print(f"\n    Leg {leg_num+1}: Direct to dest = {direct['distance']:.0f} km, "
                  f"needs {e_direct:.1f} kWh, have {current_kwh:.1f} kWh")
            if e_direct <= current_kwh * 0.92:  # can reach with 8% reserve
                legs.append({
                    'type':    'drive',
                    'from':    'Start' if leg_num == 0 else legs[-1].get('station_name', 'Station'),
                    'to':      'Destination',
                    'route':   direct,
                    'energy':  e_direct,
                    'bat_start': current_kwh,
                    'bat_end': current_kwh - e_direct,
                })
                print(f"    ✓ Can reach destination directly!")
                break

        # Can't reach destination — find the farthest reachable station
        print(f"    ✗ Can't reach directly. Searching for charging stop...")

        best_station = None
        best_station_route = None
        best_dist = 0

        for st in stations:
            if st['id'] in visited_stations:
                continue

            dist_from_current = haversine(current_lat, current_lon, st['lat'], st['lon'])
            if dist_from_current < 2:  # already here
                continue

            # Must bring us closer to destination
            dist_to_dest_from_st = haversine(st['lat'], st['lon'], e_lat, e_lon)
            dist_to_dest_current = haversine(current_lat, current_lon, e_lat, e_lon)

            if dist_to_dest_from_st >= dist_to_dest_current * 0.98:
                continue  # Not meaningfully closer (allow 2% tolerance)

            time.sleep(0.3)
            route_to_st = get_route(current_lat, current_lon, st['lat'], st['lon'])
            if not route_to_st:
                print(f"      {st['name']}: ✗ OSRM routing failed")
                continue

            e_to_st = calc_energy(route_to_st['distance'], route_to_st['speed'],
                                  congestion, weather, ev)
            reachable = e_to_st <= current_kwh * 0.93  # 7% safety margin

            print(f"      {st['name']}: {route_to_st['distance']:.0f} km, "
                  f"{e_to_st:.1f}/{current_kwh:.1f} kWh "
                  f"{'✓ reachable' if reachable else '✗ too far'}")

            if reachable and route_to_st['distance'] > best_dist:
                best_dist = route_to_st['distance']
                best_station = st
                best_station_route = route_to_st

        # Fallback: try any reachable station, even if it doesn't move us closer
        if not best_station:
            print(f"    No forward-progressing station found, trying any reachable...")
            for st in stations:
                if st['id'] in visited_stations:
                    continue
                dist_from_current = haversine(current_lat, current_lon, st['lat'], st['lon'])
                if dist_from_current < 2:
                    continue
                time.sleep(0.3)
                route_to_st = get_route(current_lat, current_lon, st['lat'], st['lon'])
                if not route_to_st:
                    continue
                e_to_st = calc_energy(route_to_st['distance'], route_to_st['speed'],
                                      congestion, weather, ev)
                if e_to_st <= current_kwh * 0.93:
                    best_station = st
                    best_station_route = route_to_st
                    print(f"      Using {st['name']} as fallback")
                    break

            if not best_station:
                print(f"    ✗ No reachable stations found from current position")
                return None

        # Mark this station as visited
        visited_stations.add(best_station['id'])

        # Drive to station
        e_to_st = calc_energy(best_station_route['distance'], best_station_route['speed'],
                              congestion, weather, ev)
        bat_at_station = current_kwh - e_to_st

        # How much to charge? Calculate based on what we need for the rest of the trip
        time.sleep(0.3)
        remaining_route = get_route(best_station['lat'], best_station['lon'], e_lat, e_lon)
        if remaining_route:
            e_remaining = calc_energy(remaining_route['distance'], remaining_route['speed'],
                                      congestion, weather, ev)
            # Charge enough to reach dest with 15% buffer, or to 80% battery, whichever is more
            charge_for_trip = max(0, e_remaining * 1.15 - bat_at_station)
            charge_to_80 = max(0, ev['battery'] * 0.80 - bat_at_station)
            charge_needed = min(max(charge_for_trip, charge_to_80),
                                ev['battery'] - bat_at_station)  # never exceed battery capacity
        else:
            charge_needed = max(0, ev['battery'] * 0.80 - bat_at_station)

        charge_time = (charge_needed / CHARGE_RATE_KW) * 60  # minutes
        total_charge_time += charge_time

        print(f"    → Driving to {best_station['name']} ({best_station_route['distance']:.0f} km)")
        print(f"    → Charging {charge_needed:.1f} kWh ({charge_time:.0f} min)")

        legs.append({
            'type':         'drive',
            'from':         'Start' if leg_num == 0 else legs[-1].get('station_name', 'Station'),
            'to':           best_station['name'],
            'route':        best_station_route,
            'energy':       e_to_st,
            'bat_start':    current_kwh,
            'bat_end':      bat_at_station,
        })
        legs.append({
            'type':          'charge',
            'station_name':  best_station['name'],
            'station':       best_station,
            'charge_kwh':    charge_needed,
            'charge_time':   charge_time,
            'bat_before':    bat_at_station,
            'bat_after':     bat_at_station + charge_needed,
        })

        current_lat = best_station['lat']
        current_lon = best_station['lon']
        current_kwh = bat_at_station + charge_needed

    if not legs or legs[-1]['type'] != 'drive' or legs[-1]['to'] != 'Destination':
        return None

    # Calculate totals
    total_dist = sum(l['route']['distance'] for l in legs if l['type'] == 'drive')
    total_drive_time = sum(l['route']['duration'] for l in legs if l['type'] == 'drive')
    total_time = total_drive_time + total_charge_time
    n_stops = sum(1 for l in legs if l['type'] == 'charge')

    return {
        'legs': legs,
        'total_dist': total_dist,
        'total_drive_time': total_drive_time,
        'total_charge_time': total_charge_time,
        'total_time': total_time,
        'n_stops': n_stops,
        'bat_at_dest': legs[-1]['bat_end'],
    }


# ══════════════════════════════════════════════════════════════
# MAP GENERATION
# ══════════════════════════════════════════════════════════════
def generate_map(s_name, e_name, s_lat, s_lon, e_lat, e_lon,
                 optimal, available_kwh, weather, ev, trip_plan=None):
    mid_lat, mid_lon = (s_lat+e_lat)/2, (s_lon+e_lon)/2
    m = folium.Map(location=[mid_lat, mid_lon], zoom_start=7, tiles='OpenStreetMap')

    folium.Marker([s_lat, s_lon], popup=f"<b>START</b><br>{s_name}",
                  icon=folium.Icon(color='green', icon='play', prefix='fa')).add_to(m)
    folium.Marker([e_lat, e_lon], popup=f"<b>DESTINATION</b><br>{e_name}",
                  icon=folium.Icon(color='red', icon='flag-checkered', prefix='fa')).add_to(m)

    if trip_plan:
        # Multi-stop route
        drive_colors = ['blue', 'darkgreen', 'purple', 'cadetblue', 'darkred']
        drive_idx = 0
        for leg in trip_plan['legs']:
            if leg['type'] == 'drive':
                path = [[c[1], c[0]] for c in leg['route']['geometry']]
                color = drive_colors[drive_idx % len(drive_colors)]
                label = (f"<b>Leg {drive_idx+1}: {leg['from']} → {leg['to']}</b><br>"
                         f"Distance: {leg['route']['distance']:.1f} km<br>"
                         f"Time: {leg['route']['duration']:.0f} min<br>"
                         f"Energy: {leg['energy']:.1f} kWh<br>"
                         f"Battery: {leg['bat_start']:.1f} → {leg['bat_end']:.1f} kWh")
                folium.PolyLine(path, weight=5, color=color, opacity=0.85,
                                tooltip=label).add_to(m)
                drive_idx += 1
            elif leg['type'] == 'charge':
                st = leg['station']
                folium.Marker(
                    [st['lat'], st['lon']],
                    popup=(f"<b>⚡ STOP {drive_idx}: {leg['station_name']}</b><br>"
                           f"Charge: {leg['charge_kwh']:.1f} kWh<br>"
                           f"Time: {leg['charge_time']:.0f} min<br>"
                           f"Battery: {leg['bat_before']:.1f} → {leg['bat_after']:.1f} kWh"),
                    icon=folium.Icon(color='orange', icon='bolt', prefix='fa')
                ).add_to(m)
    else:
        # Direct route
        colors = ['blue','green','orange','purple','darkred']
        for i, res in enumerate(optimal):
            r = res['route']
            path = [[c[1], c[0]] for c in r['geometry']]
            rem = available_kwh - res['energy']
            label = (f"<b>Route {i+1}</b> {'⭐' if i==0 else ''}<br>"
                     f"Distance: {r['distance']:.1f} km<br>"
                     f"Time: {res['time']:.1f} min<br>"
                     f"Energy: {res['energy']:.1f} kWh<br>"
                     f"Battery Left: {rem:.1f} kWh")
            folium.PolyLine(path, weight=6 if i==0 else 3,
                            color=colors[i % len(colors)],
                            opacity=0.9 if i==0 else 0.5, tooltip=label).add_to(m)

    # Legend
    mode = f"Multi-Stop ({trip_plan['n_stops']} charges)" if trip_plan else "Direct"
    legend = f"""
    <div style="position:fixed; bottom:30px; left:30px; z-index:1000;
                background:white; padding:15px; border-radius:8px;
                box-shadow:0 2px 6px rgba(0,0,0,0.3); font-size:13px; line-height:1.6;">
        <b>🔋 EV Route Planner</b> — {mode}<br>
        🚗 {ev['name']}<br>
        🌡️ {weather['temp_c']}°C &nbsp; 💨 {weather['wind_kmh']} km/h<br>
        <span style="color:green">●</span> Start &nbsp;
        <span style="color:red">●</span> Destination
        {"<br><span style='color:orange'>⚡</span> Charging Stops" if trip_plan else ""}<br>
        <small>Hover for details</small>
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))

    path = os.path.join(OUTPUT_DIR, "optimized_routes.html")
    m.save(path)
    return path


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════╗
║       🔋 EV Route Planner v4 — Multi-Stop Charging         ║
║   Live Weather • Elevation • Charging Stations • NSGA-II   ║
╚══════════════════════════════════════════════════════════════╝
    """)

    now = datetime.now()
    current_hour = now.hour

    # ── Select EV ──
    print("  Select your EV:")
    for k, v in EV_PRESETS.items():
        rng = int(v['battery'] * 1000 / v['wh_km'])
        print(f"    [{k}] {v['name']}  ({v['battery']} kWh, ~{rng} km range)")
    print(f"    [6] Custom (enter your own specs)")

    ev_choice = input("\n  Your choice [1-6] : ").strip()
    if ev_choice in EV_PRESETS:
        ev = EV_PRESETS[ev_choice]
    else:
        try:
            bat = float(input("  Battery capacity (kWh) : ").strip())
            wh  = float(input("  Consumption (Wh/km)    : ").strip())
        except ValueError:
            bat, wh = 60.0, 155
        ev = {'name': 'Custom EV', 'battery': bat, 'mass': 1600,
              'cd': 0.30, 'area': 2.3, 'cr': 0.011, 'eff': 0.88, 'regen': 0.62,
              'wh_km': wh}

    print(f"\n  🚗 Selected: {ev['name']} ({ev['battery']} kWh)")
    print()

    # ── User Input ──
    start_input = input("  📍 Enter START location  : ").strip()
    end_input   = input("  📍 Enter DESTINATION     : ").strip()
    try:
        battery_pct = float(input("  🔋 Current battery %     : ").strip())
    except ValueError:
        battery_pct = 80.0

    available_kwh = (battery_pct / 100.0) * ev['battery']
    est_range = estimate_range_km(available_kwh, ev,
                                  {'temp_c': 25, 'wind_kmh': 0, 'wind_dir': 0}, 0)
    print(f"  📏 Estimated range: ~{est_range:.0f} km")
    print()

    # ── Step 1: Geocode ──
    print("─" * 60)
    print("  STEP 1 : Resolving locations")
    print("─" * 60)
    s_lat, s_lon, s_name = geocode(start_input)
    if not s_lat:
        print(f"  ✗ Could not find '{start_input}'."); exit()
    print(f"  ✓ Start : {s_name} ({s_lat:.4f}, {s_lon:.4f})")

    e_lat, e_lon, e_name = geocode(end_input)
    if not e_lat:
        print(f"  ✗ Could not find '{end_input}'."); exit()
    print(f"  ✓ End   : {e_name} ({e_lat:.4f}, {e_lon:.4f})")

    straight_dist = haversine(s_lat, s_lon, e_lat, e_lon)
    print(f"  📏 Straight-line distance: {straight_dist:.0f} km")
    print()

    # ── Step 2: Live Weather ──
    print("─" * 60)
    print("  STEP 2 : Fetching LIVE weather")
    print("─" * 60)
    weather = fetch_weather(s_lat, s_lon)
    print(f"  🌡️  Temperature  : {weather['temp_c']}°C")
    print(f"  💨 Wind          : {weather['wind_kmh']} km/h")

    # Recompute range with actual weather
    cong_level, cong_label = estimate_congestion(current_hour)
    real_range = estimate_range_km(available_kwh, ev, weather, cong_level)
    print(f"  📏 Adjusted range : ~{real_range:.0f} km (with current conditions)")
    print()

    # ── Step 3: Traffic ──
    print("─" * 60)
    print("  STEP 3 : Traffic estimation")
    print("─" * 60)
    print(f"  🕐 Time    : {now.strftime('%I:%M %p')}")
    print(f"  🚦 Traffic : {cong_label}")
    print()

    # ── Step 4: Fetch Routes ──
    print("─" * 60)
    print("  STEP 4 : Fetching real road routes")
    print("─" * 60)
    routes = fetch_routes(s_lat, s_lon, e_lat, e_lon, 20, cong_level)
    if not routes:
        print("  ✗ No routes found."); exit()
    print()

    # ── Step 5: Elevation ──
    print("─" * 60)
    print("  STEP 5 : Fetching real elevation data")
    print("─" * 60)
    elev_data = []
    for i, r in enumerate(routes):
        ep = fetch_elevation(r['geometry'], 8)
        if ep:
            cl, de, ne = calc_elevation_energy(ep, ev['mass'], ev['eff'], ev['regen'])
        else:
            cl, de, ne = 0, 0, 0
        elev_data.append({'profile': ep, 'climb': cl, 'descent': de, 'net_energy': ne})
        print(f"    Route {i+1:2d}/{len(routes)}", end='\r')
    print(f"\n  ✓ Done")
    print()

    # ── Step 6: ML Models ──
    print("─" * 60)
    print("  STEP 6 : Training ML models")
    print("─" * 60)
    traffic_df, charge_df = gen_data()
    models = MLModels()
    models.train(traffic_df, charge_df)
    print(f"  🔋 Battery: {battery_pct}% ({available_kwh:.1f} kWh)")
    print()

    # ── Step 7: NSGA-II ──
    print("─" * 60)
    print("  STEP 7 : Running NSGA-II optimisation")
    print("─" * 60)
    optimal, all_metrics = optimise(models, routes, available_kwh, weather, ev, elev_data)

    # ── Decision: Direct or Multi-stop? ──
    if optimal:
        # ── DIRECT ROUTE ──
        print()
        print("═" * 60)
        print("  🏁 OPTIMISED ROUTE (Direct — No Charging Needed)")
        print("═" * 60)
        print()
        print(f"  {'#':<3} {'Dist':<9} {'Time':<9} {'Energy':<10} {'Battery Left':<14}")
        print("  " + "─" * 50)

        for i, res in enumerate(optimal):
            r   = res['route']
            rem = available_kwh - res['energy']
            star = " ⭐" if i == 0 else ""
            print(f"  {i+1:<3} {r['distance']:<7.1f}km {res['time']:<7.1f}m "
                  f"{res['energy']:<8.1f}kWh {rem:<10.1f}kWh{star}")

        b = optimal[0]
        rem = available_kwh - b['energy']
        print()
        print("  ┌──────────────────────────────────────────────────┐")
        print("  │  🏆 RECOMMENDED                                 │")
        print("  ├──────────────────────────────────────────────────┤")
        print(f"  │  Distance    : {b['route']['distance']:<8.1f} km               │")
        print(f"  │  Time        : {b['time']:<8.1f} min              │")
        print(f"  │  Energy      : {b['energy']:<8.1f} kWh              │")
        print(f"  │  Battery Left: {rem:<8.1f} kWh ({rem/ev['battery']*100:.0f}%)       │")
        print("  └──────────────────────────────────────────────────┘")

        map_path = generate_map(s_name, e_name, s_lat, s_lon, e_lat, e_lon,
                                optimal, available_kwh, weather, ev)

    else:
        # ── MULTI-STOP CHARGING ──
        min_e = min(m[1] for m in all_metrics)
        best_idx = min(range(len(all_metrics)), key=lambda i: all_metrics[i][1])
        best_route = routes[best_idx]

        print()
        print("  ╔════════════════════════════════════════════════════════╗")
        print("  ║  ⚠  Battery insufficient — planning charging stops   ║")
        print("  ╚════════════════════════════════════════════════════════╝")
        print(f"\n  Energy needed : {min_e:.1f} kWh")
        print(f"  Battery avail : {available_kwh:.1f} kWh")
        print(f"  Shortfall     : {min_e - available_kwh:.1f} kWh")

        trip_plan = plan_multi_stop_route(
            s_lat, s_lon, e_lat, e_lon, available_kwh,
            weather, ev, cong_level, best_route
        )

        if trip_plan:
            print()
            print("═" * 60)
            print(f"  🏁 TRIP PLAN ({trip_plan['n_stops']} Charging Stop{'s' if trip_plan['n_stops']>1 else ''})")
            print("═" * 60)
            print()

            step = 0
            for leg in trip_plan['legs']:
                if leg['type'] == 'drive':
                    step += 1
                    r = leg['route']
                    print(f"  🚗 LEG {step}: {leg['from']} → {leg['to']}")
                    print(f"     Distance : {r['distance']:.1f} km")
                    print(f"     Time     : {r['duration']:.0f} min")
                    print(f"     Energy   : {leg['energy']:.1f} kWh")
                    print(f"     Battery  : {leg['bat_start']:.1f} → {leg['bat_end']:.1f} kWh")
                    print()
                elif leg['type'] == 'charge':
                    print(f"  ⚡ CHARGE at {leg['station_name']}")
                    print(f"     Charge   : {leg['charge_kwh']:.1f} kWh in {leg['charge_time']:.0f} min")
                    print(f"     Battery  : {leg['bat_before']:.1f} → {leg['bat_after']:.1f} kWh")
                    print()

            print("  ┌──────────────────────────────────────────────────┐")
            print("  │  📊 TRIP SUMMARY                                │")
            print("  ├──────────────────────────────────────────────────┤")
            print(f"  │  Total Distance : {trip_plan['total_dist']:<8.1f} km              │")
            print(f"  │  Driving Time   : {trip_plan['total_drive_time']:<8.0f} min             │")
            print(f"  │  Charging Time  : {trip_plan['total_charge_time']:<8.0f} min             │")
            print(f"  │  Total Time     : {trip_plan['total_time']:<8.0f} min             │")
            print(f"  │  Charging Stops : {trip_plan['n_stops']:<8d}                  │")
            print(f"  │  Battery@Dest   : {trip_plan['bat_at_dest']:<8.1f} kWh             │")
            print("  └──────────────────────────────────────────────────┘")

            map_path = generate_map(s_name, e_name, s_lat, s_lon, e_lat, e_lon,
                                    [], available_kwh, weather, ev, trip_plan)
        else:
            print("\n  ✗ Could not find enough charging stations along this route.")
            print("    Suggestions:")
            print("    • Charge your vehicle to a higher % before starting")
            print("    • Try a shorter trip or a different route")
            map_path = None

    if map_path:
        print()
        print(f"  ✓ Map saved: {map_path}")
        try:
            webbrowser.open('file://' + os.path.realpath(map_path))
            print("  ✓ Map opened in browser!")
        except Exception:
            print("  → Open 'optimized_routes.html' manually.")

    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  ✓ DONE — Route optimised with real-world data!            ║")
    print("╚══════════════════════════════════════════════════════════════╝")
