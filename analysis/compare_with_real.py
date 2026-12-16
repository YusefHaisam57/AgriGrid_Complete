"""Compare the model's 30-day water/electricity per pivot with REAL logs (data/real_logs_template.csv format, daily rows).
python -m analysis.compare_with_real data/real_logs.csv"""
import sys, csv, collections
real = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0])
for r in csv.DictReader(open(sys.argv[1])):
    a = real[r["pivot"]]; a[0] += float(r["water_m3"] or 0); a[1] += float(r["pump_kwh"] or 0); a[2] += float(r["grid_kwh"] or 0); a[3] += 1
mod = {}
for r in csv.DictReader(open("results/data_driven_pivots.csv")):
    if r["controller"] in ("fixed", "smart"): mod[(r["pivot"], r["controller"])] = r
print("pivot | days | REAL m3 | model-conventional m3 | model-need-based m3 | REAL kWh | model-need kWh | real vs need-based water")
for p, (w, k, g, n) in sorted(real.items()):
    sc = 30.0 / max(n, 1); f, s = mod.get((p, "fixed")), mod.get((p, "smart"))
    if not f: continue
    print(f"{p} | {n} | {w*sc:.0f} | {float(f['water_m3']):.0f} | {float(s['water_m3']):.0f} | {k*sc:.0f} | {float(s['load_kwh']):.0f} | {100*(w*sc/float(s['water_m3'])-1):+.0f}%")
