# od-dash

A Dash web app that estimates how goods move between the regions of Greece and shows the resulting flows on the road network.

You pick a production and consumption table (tonnes per region) and an impedance matrix. The app computes an origin-destination (OD) matrix with a gravity model, routes every flow over a graph of the 74 regional units, and draws the load on each road link on an interactive map. The interface is in Greek.

Built in 2021-22 at the National Technical University of Athens (NTUA) for freight-transport research, with agricultural product flows as the main use case.

## What it does

1. **Inputs.** A tab-separated table with production and consumption per region (`data/prod_cons/`) and an impedance ("resistance") matrix between regions (`data/resistance/`). The repo includes exponential, inverse-power and custom distance-decay matrices.
2. **Trip distribution.** A doubly constrained gravity model, `T_ij = A_i · O_i · B_j · D_j · f(c_ij)`. The balancing factors `A_i` and `B_j` are updated in turns (the Furness method) until each region's row and column totals match its production and consumption.
3. **Internal consumption (optional).** A slider sets the share of each region's output that is consumed locally. That share is taken out before distribution and written back on the matrix diagonal.
4. **Network loading.** Each OD flow follows the shortest path (Dijkstra, NetworkX) on a graph of regional-unit centroids and their neighbours. Road distances and route shapes come from an OSRM server. The flows add up to a load on each of the 120 links.
5. **Map and tables.** The map (Plotly, OpenStreetMap tiles) scales the colour and width of each link by its load. Tables show the tonnes on each link, the tonnes per region, and the port-to-island links.
6. **Several products.** Saved OD matrices can be combined to show the total load from several products. Results download as CSV.

Each user logs in (HTTP basic auth) and gets their own results folder.

## Project layout

```
src/od_agro.py                 Dash app: layout, callbacks, login
src/four_step_model_updated.py gravity model and balancing
src/print_data_to_map.py       network loading and map drawing
src/graphs/                    centroid graph, nodes and edges, OSRM geometry
src/osrm_client.py             small client for the OSRM route service
data/prod_cons/                production / consumption tables
data/resistance/               impedance matrices
data/geodata_names/            regional-unit centroids and neighbours
data/edges_list.csv            network links and which ones to draw
```

## Running it

You need Python 3.8, because the app uses the Dash 1.x API of 2021. If your system has no Python 3.8, `uv python install 3.8` gets one.

**1. An OSRM server with the roads of Greece.** The app asks it for the road distance and shape of every link when it starts:

```bash
wget https://download.geofabrik.de/europe/greece-latest.osm.pbf
docker run -t -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend osrm-extract -p /opt/car.lua /data/greece-latest.osm.pbf
docker run -t -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend osrm-partition /data/greece-latest.osrm
docker run -t -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend osrm-customize /data/greece-latest.osrm
docker run -t -p 5000:5000 -v "$PWD:/data" ghcr.io/project-osrm/osrm-backend osrm-routed --algorithm mld /data/greece-latest.osrm
```

**2. The app**, from the repository root (the data paths are relative to it):

```bash
python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OD_DASH_USERS="babis:choose-a-password"   # one or more name:password pairs, comma-separated
python src/od_agro.py
```

Then open http://localhost:8056 and log in.

## Configuration

| Variable | Meaning | Default |
|---|---|---|
| `OD_DASH_USERS` | Logins, as `name:password,name2:password2`. The app won't start without it. | none |
| `OSRM_URL` | Address of the OSRM server | `http://localhost:5000` |

A user's own production and consumption tables can go in `data/prod_cons/<name>/`. Users without such a folder see the shared tables in `data/prod_cons/`. Each user's results are saved in `data/od_matrices/<name>/`, which git ignores.
