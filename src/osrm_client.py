"""Small client for the route service of an OSRM server.

It replaces the python-osrm package, which needs GDAL and an old matplotlib
just to be imported. od-dash only needs `Point` and `simple_route`, so this
module provides those two with the same request defaults, returning the full
JSON response as before.

The server address comes from the OSRM_URL environment variable
(default http://localhost:5000).
"""
import json
import os
from collections import namedtuple
from urllib.request import urlopen

OSRM_URL = os.environ.get('OSRM_URL', 'http://localhost:5000').rstrip('/')

Point = namedtuple('Point', ('longitude', 'latitude'))


def simple_route(origin, destination, profile='driving', overview='simplified'):
    """Return OSRM's route response (a dict) for the road route between two Points."""
    coords = ';'.join('{},{}'.format(p.longitude, p.latitude) for p in (origin, destination))
    url = ('{}/route/v1/{}/{}?overview={}&steps=false&alternatives=false'
           '&geometries=polyline&annotations=true&continue_straight=default').format(
               OSRM_URL, profile, coords, overview)
    with urlopen(url, timeout=30) as response:
        result = json.loads(response.read().decode('utf-8'))
    if result.get('code') != 'Ok':
        raise RuntimeError('OSRM route request failed: {}'.format(
            result.get('message', result.get('code'))))
    return result
