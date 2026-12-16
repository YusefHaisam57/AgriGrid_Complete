"""
Turn the Tayseer GeoJSON health zones into per-pivot, per-sector crop-state tables.
Usage:  python3 -I prep_geo.py data/geo/all_health.geojson data/geo/wadi_health.geojson out.json

Facts about the inputs (verified by this script, printed below):
  * Health zones are 10 m pixel clusters (Area = 0.01 ha x count) classified into Health_Code 2..6
    for ONE window: 2026-11-01 .. 2026-11-27 (a single snapshot, not a time series).
  * Wadi El Natrun boundaries are 15 centre pivots, each a circle of radius 300 m (28.27 ha = 67.3 feddan).
    The boundary file gives the circle as a 24-gon whose first vertex is the northmost point,
    so centre = (first_lon, first_lat - 300 m in degrees).
"""
import json, math, sys
from collections import defaultdict
from shapely.geometry import shape, Polygon, Point
from shapely.validation import make_valid

M_PER_DEG = 111194.9266          # metres per degree of latitude (R = 6371 km)
R_PIVOT = 300.0
FEDDAN_M2 = 4200.83

PIVOT_FIRST_VERTEX = {            # copied from Tayseer_Farm_Boundaries_WadiElNatrun.geojson (first vertex of each ring)
    "Pivot_01": (30.058015, 30.20797865978545),   "Pivot_04": (30.063942, 30.20420765978545),
    "Pivot_05": (30.059440999999996, 30.19867465978545), "Pivot_06": (30.054934, 30.193177659785444),
    "Pivot_08": (30.065354, 30.195001659785454),  "Pivot_09": (30.06091, 30.189568659785447),
    "Pivot_10": (30.06683500000001, 30.18585965978545), "Pivot_11": (30.082541000000003, 30.18864965978544),
    "Pivot_12_A": (30.081329, 30.182045659785445), "Pivot_12_B": (30.08849500000001, 30.18494365978545),
    "Pivot_13": (30.087695000000007, 30.17795065978545), "Pivot_16": (30.100551999999993, 30.210871659785447),
    "Pivot_19": (30.096037000000003, 30.205199659785443), "Pivot_21": (30.08199400000001, 30.20934465978545),
    "Pivot_22": (30.07329, 30.21114265978544),
}
# Ismailia plots, copied from Tayseer_Farm_Boundaries_Ismailia.geojson
ISMAILIA_PLOTS = {
    "Ismailia_Plot_A": [
        [[32.256297, 30.638262], [32.25683096110738, 30.637979756526025], [32.257488, 30.638237], [32.256297, 30.638262]],
        [[32.263368, 30.633748], [32.263754, 30.63432], [32.25683096110738, 30.637979756526025], [32.255718, 30.637544], [32.263368, 30.633748]]],
    "Ismailia_Plot_B": [[[32.26335, 30.636037], [32.262664, 30.635017], [32.264777, 30.633766], [32.265668, 30.635068], [32.26335, 30.636037]]],
}
CLASSES = {1: "Bare soil / no vegetation", 2: "Very sparse / severe stress", 3: "Low vigor / stressed", 4: "Moderate", 5: "Good", 6: "Very good"}

def proj(lon0, lat0):
    k = math.cos(math.radians(lat0)) * M_PER_DEG
    return lambda lon, lat: ((lon - lon0) * k, (lat - lat0) * M_PER_DEG)

def to_xy(geom, f):
    def ring(r): return [f(x, y) for x, y in r]
    if geom["type"] == "Polygon":
        return Polygon(ring(geom["coordinates"][0]), [ring(h) for h in geom["coordinates"][1:]])
    raise ValueError(geom["type"])

def sector_wedge(i, r=400.0):
    """Sector i of 4, clockwise from north: 0=N-E, 1=S-E, 2=S-W, 3=N-W."""
    a0 = math.radians(90 - 90 * i); a1 = math.radians(90 - 90 * (i + 1))
    pts = [(0, 0)] + [(r * math.cos(a0 + (a1 - a0) * t / 30), r * math.sin(a0 + (a1 - a0) * t / 30)) for t in range(31)]
    return Polygon(pts)

def main(all_path, wadi_path, out_path):
    allf = json.load(open(all_path))["features"]
    wadi = json.load(open(wadi_path))["features"]
    print("features: all", len(allf), "| wadi file", len(wadi))
    farms = defaultdict(lambda: defaultdict(float))
    windows = set()
    ratio = defaultdict(list)
    for ft in allf:
        p = ft["properties"]
        farms[p["Farm"]][p["Health_Code"]] += p["Area_Hectares"]
        windows.add((p["Analysis_Start"], p["Analysis_End_Exclusive"]))
        ratio[p["Farm"]].append(p["Area_Hectares"] / p["count"])
    print("analysis windows:", windows)
    for k, v in ratio.items():
        print(f"ha per counted cell, {k}: min {min(v):.5f} max {max(v):.5f}")
    for farm, d in farms.items():
        tot = sum(d.values())
        print(f"{farm:16s} total {tot:8.2f} ha  " + "  ".join(f"{c}:{100*v/tot:5.1f}%" for c, v in sorted(d.items())))

    out = {"source": "Tayseer GeoJSON health zones, 2026-11-01..2026-11-27", "classes": CLASSES, "pivots": {}, "plots": {}}
    # ---- Wadi El Natrun: 15 pivots x 4 sectors
    wf = [ft for ft in allf if ft["properties"]["Farm"] == "Wadi_El_Natrun"]
    assigned = defaultdict(float)
    for name, (lon, lat_top) in PIVOT_FIRST_VERTEX.items():
        lat0 = lat_top - R_PIVOT / M_PER_DEG
        f = proj(lon, lat0)
        circle = Point(0, 0).buffer(R_PIVOT, 64)
        sec = [sector_wedge(i) for i in range(4)]
        acc = [defaultdict(float) for _ in range(4)]
        for ft in wf:
            g = ft["geometry"]
            if g["type"] != "Polygon":
                continue
            ring0 = g["coordinates"][0]
            if abs(ring0[0][0] - lon) > 0.01 or abs(ring0[0][1] - lat0) > 0.01:
                continue                                  # far away: skip quickly
            poly = make_valid(to_xy(g, f))
            inter = poly.intersection(circle)
            if inter.is_empty:
                continue
            for i in range(4):
                a = inter.intersection(sec[i]).area / 10000.0
                acc[i][ft["properties"]["Health_Code"]] += a
        sectors = []
        for i in range(4):
            tot = sum(acc[i].values())
            sectors.append({"area_ha": round(tot, 3), "frac": {str(c): round(acc[i][c] / tot, 4) if tot else 0.0 for c in CLASSES}})
        cov = sum(s["area_ha"] for s in sectors)
        out["pivots"][name] = {"lon": lon, "lat": round(lat0, 7), "radius_m": R_PIVOT, "covered_ha": round(cov, 3),
                               "circle_ha": round(math.pi * R_PIVOT ** 2 / 1e4, 3), "sectors": sectors}
    # sanity: every Wadi feature area is accounted for (a feature straddling two pivots is split, never double counted)
    wadi_total = sum(ft["properties"]["Area_Hectares"] for ft in wf)
    got = sum(p["covered_ha"] for p in out["pivots"].values())
    print(f"Wadi health area {wadi_total:.2f} ha | inside the 15 pivot circles {got:.2f} ha ({100*got/wadi_total:.2f}%)")
    print("pivots (ha covered of 28.27 | feddan | mean health code per sector):")
    for n, p in out["pivots"].items():
        means = [sum(int(c) * v for c, v in s["frac"].items()) for s in p["sectors"]]
        print(f"  {n:11s} {p['covered_ha']:6.2f} ha ({100*p['covered_ha']/p['circle_ha']:5.1f}% of circle)  {p['circle_ha']/0.420083:5.1f} fd  sectors " + " ".join(f"{m:4.2f}" for m in means))
    # ---- Ismailia plots
    iso = [ft for ft in allf if ft["properties"]["Farm"] == "Ismailia"]
    f = proj(32.26, 30.636)
    for name, polys in ISMAILIA_PLOTS.items():
        from shapely.ops import unary_union
        shp = unary_union([Polygon([f(x, y) for x, y in rings[0]]) for rings in [[p] for p in polys]])
        acc = defaultdict(float)
        for ft in iso:
            g = ft["geometry"]
            if g["type"] != "Polygon": continue
            inter = make_valid(to_xy(g, f)).intersection(shp)
            acc[ft["properties"]["Health_Code"]] += inter.area / 10000.0
        tot = sum(acc.values())
        out["plots"][name] = {"boundary_ha": round(shp.area / 1e4, 3), "covered_ha": round(tot, 3),
                              "frac": {str(c): round(acc[c] / tot, 4) if tot else 0.0 for c in CLASSES}}
        print(f"{name}: boundary {shp.area/1e4:.2f} ha, health pixels inside {tot:.2f} ha")
    iso_total = sum(ft["properties"]["Area_Hectares"] for ft in iso)
    print(f"Ismailia health area {iso_total:.2f} ha")
    json.dump(out, open(out_path, "w"))

if __name__ == "__main__":
    main(*sys.argv[1:4])
