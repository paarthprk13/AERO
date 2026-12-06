# EV Route Planner

A command-line tool that plans an electric-vehicle trip between two places. It checks whether your current battery can make the trip, picks the best route if it can, and builds a multi-stop charging plan if it can't. Results are saved as an interactive map.

**No API keys required.** Everything runs on free, public services.

## Features

- **Real road routes** from OSRM, including alternatives and randomised via-point variations
- **Live weather** (temperature and wind) from Open-Meteo, factored into energy use
- **Elevation data** from Open Elevation, with climb energy and regenerative-braking credit
- **Real charging stations** from OpenStreetMap via the Overpass API
- **Multi-objective optimisation** (NSGA-II via DEAP) that trades off travel time against energy use
- **Multi-stop charging planner** that chains legs and charging stops when the battery isn't enough
- **Interactive map** (Folium) with route legs, charging stops and hover details
- **EV presets** for five popular cars, plus a custom option

## Requirements

- Python 3.8+
- An internet connection

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python ev_route_planner.py
```

You'll be prompted for:

1. **EV model**: choose 1–5 for a preset, or 6 to enter your own battery size (kWh) and consumption (Wh/km)
2. **Start location**: any place name Nominatim can geocode (e.g. `Chennai`)
3. **Destination**
4. **Current battery %**

The script prints each step as it runs, then shows the result and writes `optimized_routes.html` next to the script. It opens the map in your browser automatically.

### Built-in EV presets

| # | Model | Battery (kWh) | Consumption (Wh/km) |
|---|-------|--------------|---------------------|
| 1 | Tata Nexon EV (Long Range) | 40.5 | 155 |
| 2 | MG ZS EV | 50.3 | 160 |
| 3 | Hyundai Kona Electric | 64.0 | 152 |
| 4 | Tesla Model 3 (Standard) | 60.0 | 145 |
| 5 | BYD Atto 3 | 60.5 | 158 |

## How it works

1. **Geocode** the start and destination (Nominatim).
2. **Fetch weather** at the start point (Open-Meteo).
3. **Estimate traffic** from the current local hour (rush hour = heavy, shoulder hours = moderate, otherwise free flow).
4. **Fetch routes** from OSRM: the direct route and its alternatives, plus 20 variations routed through randomly offset midpoints.
5. **Fetch elevation** at sample points along each route and compute net climb energy minus regen.
6. **Train ML models** (see notes below) and predict travel time per route.
7. **Optimise** with NSGA-II, minimising travel time and energy. Routes that would use more than 90% of the available battery are rejected.
8. **Decide**:
   - If at least one route is feasible, print the Pareto-optimal routes and recommend the fastest.
   - Otherwise, plan a multi-stop trip: find charging stations in a bounding box around the trip, repeatedly drive to the farthest reachable station that makes progress toward the destination, charge, and continue until the destination is reachable.

### Energy model

Consumption starts from the EV's rated Wh/km and is scaled by multiplicative factors for speed, traffic, wind and temperature (HVAC load). Elevation energy is added on top. Safety margins are 10% for direct routes and 7–8% for each leg of a multi-stop plan.

### Charging assumptions

- Fixed DC fast-charge rate of **50 kW** (`CHARGE_RATE_KW`)
- At each stop the car charges enough to finish the trip with a 15% buffer, or to 80% battery, whichever is greater, capped at full capacity

## Output

- **Terminal**: step-by-step progress, a route table (direct) or a leg-by-leg trip plan with a summary (multi-stop)
- **`optimized_routes.html`**: interactive map with start/destination markers, route polylines, charging-stop markers and a legend

## Limitations

- **The ML models are trained on synthetic data** generated in the script, not real traffic or charging logs. The random forest regressor is used for travel-time prediction; the congestion classifier and KNN charge-class model are trained but their predictions aren't used in route selection.
- **Traffic is a time-of-day heuristic** based on the machine's local clock, not live traffic.
- **Weather is sampled once** at the start location and applied to the whole trip.
- **Elevation is coarse**: roughly 8–12 sample points per route, and the public API can be slow or unavailable (the code then assumes flat terrain).
- **Station search uses a bounding box**, not a true corridor, and the data has no live availability, connector type or power rating.
- **Multi-stop planning is greedy**, not globally optimal, and is capped at 10 legs.
- **Public servers are used**: OSRM's demo server, Nominatim and Overpass have usage limits and no uptime guarantees. The script issues roughly 20+ routing requests per run. Be considerate, and consider self-hosting for heavy use.
- Preset vehicle specs are approximate. The physics parameters `cd`, `area` and `cr` are defined but the energy model currently relies on `wh_km`, `mass`, `eff` and `regen`.

If any API fails, the script falls back to defaults (25 °C, no wind, flat terrain) or reports that no routes or stations were found.

## Customising

- Add or edit cars in `EV_PRESETS`
- Change the charging power with `CHARGE_RATE_KW`
- Adjust search width via the `buffer` argument of `find_stations_along_route` (degrees)
- Tune the optimiser (population 100, 50 generations) in `optimise()`
- Safety-reserve thresholds are in `optimise()` and `plan_multi_stop_route()`

## Data sources & attribution

- [Nominatim](https://nominatim.org/) — geocoding
- [OSRM](https://project-osrm.org/) — routing
- [Open-Meteo](https://open-meteo.com/) — weather
- [Open Elevation](https://open-elevation.com/) — elevation
- [Overpass API](https://overpass-api.de/) — charging stations
- Map data © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors

## Disclaimer

Estimates are approximate. Always keep a comfortable battery reserve and verify charger availability before relying on a plan for a real trip.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
