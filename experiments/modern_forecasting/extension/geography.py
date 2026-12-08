"""Build 30 geographically contiguous where possible groups from official boundaries."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd


BOROUGH_COUNTS = {"Bronx": 5, "Brooklyn": 8, "Manhattan": 8, "Queens": 7, "Staten Island": 2}


class Grouping:
    def __init__(self, keys):
        self.keys, self.membership = np.unique(keys, return_inverse=True)
        self.order = np.argsort(self.membership, kind="stable")
        _, self.starts = np.unique(self.membership[self.order], return_index=True)

    def sum(self, values):
        return np.add.reduceat(values[:, self.order, ...], self.starts, axis=1)

    def expand(self, values):
        return values[:, self.membership, ...]


def merge_zones(zones, shapes, region_count):
    boundaries = {i: shapes[i].boundary.buffer(1.0) for i in zones}
    links = {i: set() for i in zones}
    for k, i in enumerate(zones):
        for j in zones[k + 1:]:
            if boundaries[i].intersection(shapes[j].boundary).length > 15:
                links[i].add(j)
                links[j].add(i)
    groups = {i: {i} for i in zones}
    components = []
    unseen = set(zones)
    while unseen:
        pending = [min(unseen)]
        component = set(pending)
        unseen -= component
        while pending:
            node = pending.pop()
            add = links[node] & unseen
            unseen -= add
            pending.extend(sorted(add))
            component |= add
        components.append(sorted(component))
    center = {i: np.array([shapes[i].centroid.x, shapes[i].centroid.y]) for i in zones}
    bridges = []
    # Attach disconnected island components to their nearest same-borough group.
    # The bridge is recorded separately so it is never presented as a land border.
    if len(components) > 1:
        principal = set(max(components, key=lambda c: (len(c), -min(c))))
        for component in sorted(components):
            if set(component) == principal:
                continue
            i, j = min(((i, j) for i in component for j in principal),
                       key=lambda edge: (shapes[edge[0]].distance(shapes[edge[1]]), edge))
            links[i].add(j)
            links[j].add(i)
            bridges.append([i, j])
    while len(groups) > region_count:
        candidates = []
        for i, members in sorted(groups.items()):
            reachable = set.union(*(links[j] for j in members))
            a = np.mean([center[j] for j in sorted(members)], axis=0)
            for k in sorted(groups):
                other = groups[k]
                if i >= k or not other & reachable:
                    continue
                b = np.mean([center[j] for j in sorted(other)], axis=0)
                # Ward linkage keeps nearby, similarly sized groups together.
                score = np.square(a-b).sum() * len(members) * len(other) / (len(members)+len(other))
                candidates.append((score, i, k))
        if not candidates:
            raise ValueError("No adjacent region merge available")
        _, i, j = min(candidates)
        groups[i] |= groups.pop(j)
    return sorted(sorted(members) for members in groups.values()), bridges


def run(shapefile, lookup, destination):
    import hashlib
    import shapefile as shp
    from shapely import make_valid
    from shapely.geometry import shape

    table = pd.read_csv(lookup).set_index("LocationID")
    with tempfile.TemporaryDirectory() as temp, ZipFile(shapefile) as archive:
        archive.extractall(temp)
        path = next(Path(temp).rglob("*.shp"))
        reader = shp.Reader(str(path), encoding="utf-8")
        shapes = {int(record.record["LocationID"]): make_valid(shape(record.shape.__geo_interface__))
                  for record in reader.iterShapeRecords()}
    groups, bridges = [], []
    for borough, count in BOROUGH_COUNTS.items():
        zones = sorted(table.index[table.Borough.eq(borough)])
        memberships, borough_bridges = merge_zones(zones, shapes, count)
        bridges.extend(borough_bridges)
        for members in memberships:
            groups.append({"region": len(groups)+1, "borough": borough, "zones": members,
                           "zone_names": table.loc[members, "Zone"].tolist()})
    assert len(groups) == 30 and Counter(i for g in groups for i in g["zones"]) == Counter(range(2,264))
    output = {"source_url":"https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip",
              "source_sha256":hashlib.sha256(shapefile.read_bytes()).hexdigest(),
              "method":"Borough-constrained Ward linkage on official shape centroids and shared borders; nearest same-borough connection for islands.",
              "coordinates":"NAD83 New York Long Island State Plane, feet",
              "non_border_connections":bridges, "regions":groups}
    destination.write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapefile", type=Path)
    parser.add_argument("lookup", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    run(args.shapefile,args.lookup,args.destination)
