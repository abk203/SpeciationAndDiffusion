import numpy as np

def slope(n, y):
    return np.polyfit(np.log(n), y, 1)[0]

runs = {"scaled": "e3a_scaled.npz", "raw": "raw.npz", "steps500": "s500.npz",
        "steps2000": "s2000.npz", "fe0.03": "f03.npz", "fe0.10": "f10.npz",
        "d128": "d128.npz", "phic16": "phic16.npz", "np20k": "np20k.npz", "d256": "d256.npz"}

for name, f in runs.items():
    z = np.load(f)
    for d in np.unique(z["d"]):
        m = z["d"] == d
        n = z["n"][m]
        ph = z["phic"][m]
        ph_txt = (f" phiC {slope(n, ph):+.3f} off {np.mean(ph - z['eq10'][m]):+.3f}"
                  if not np.isnan(ph).any() else "")
        print(f"{name:10s} d={int(d):3d} slope: Eq10 {slope(n, z['eq10'][m]):+.3f} "
              f"nn {slope(n, z['nn'][m]):+.3f} fe {slope(n, z['fe'][m]):+.3f}{ph_txt} | "
              f"off nn {np.mean(z['nn'][m]-z['eq10'][m]):+.3f} "
              f"fe {np.mean(z['fe'][m]-z['eq10'][m]):+.3f}")