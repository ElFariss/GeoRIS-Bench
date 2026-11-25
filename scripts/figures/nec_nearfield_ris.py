"""NEC-2 near field of the 64-wire 1-bit RIS under a broadside plane wave (PyNEC).

Mirrors src/atomwise_ris/physics/nec.py (WireGeometry.context): PEC thin wires along +z,
extended thin-wire kernel, free space, odd segment count, 1-bit loads on each wire's centre segment.
Excitation: EX type 1 plane wave arriving from +x (theta=90, phi=0), E along z (eta=0).

Output npz: complex E{x,y,z}_scat_{off,gradient} = SCATTERED field (NE returns scattered only for plane waves; incident wave is exp(+jkx) V/m)
on the plane z = mean(centres_z). Grid arrays gx, gy are flat (NEC ordering); xs, ys are the axes.
  python nec_nearfield_ris.py --geometry geometry.json --out nec_field.npz [--segments 81] [--step 0.005]
"""
import argparse
import json
import time

import numpy as np
import PyNEC

C0 = 299792458.0
LOADS = np.array([1.0 - 10.79906419239132j, 1.0 + 129.2009358076087j])  # 1-bit loads: bit 0, bit 1 (ohm)


def build(centers, length, radius, freq, segments, bits, eta=0.0):
    n = PyNEC.nec_context()
    g = n.get_geometry()
    for q, (x, y, z) in enumerate(centers):
        g.wire(q + 1, segments, x, y, z - length / 2, x, y, z + length / 2, radius, 1, 1)
    n.geometry_complete(0)
    n.set_extended_thin_wire_kernel(True)
    n.fr_card(0, 1, freq / 1e6, 0)
    n.pt_card(0, 0, 0, 0)
    mid = segments // 2 + 1
    for q, b in enumerate(bits):
        ld = LOADS[int(b)]
        n.ld_card(4, q + 1, mid, mid, float(ld.real), float(ld.imag), 0)
    # Plane wave: theta/phi = direction the wave comes FROM (theta=90, phi=0 -> from +x, travelling -x).
    # eta = polarisation angle; with theta=90 theta-hat = -z, so eta=0 gives E || z. Linear: axial ratio 0.
    n.ex_card(1, 1, 1, 0, 90.0, 0.0, eta, 0.0, 0.0, 0.0)
    return n


def near_field(n, xs, ys, z):
    nx, ny = len(xs), len(ys)
    n.ne_card(0, nx, ny, 1, float(xs[0]), float(ys[0]), float(z),
              float(xs[1] - xs[0]), float(ys[1] - ys[0]), 0.0)
    n.xq_card(0)
    nf = n.get_near_field_pattern(0)
    out = {}
    for c in "xyz":
        out["E" + c] = np.asarray(getattr(nf, f"get_field_{c}")())
    out["gx"], out["gy"] = np.asarray(nf.get_x()), np.asarray(nf.get_y())
    return out


def incident(x, k):
    # unit-amplitude plane wave travelling along -x, e^{+j omega t} convention, phase 0 at x = 0, E along +/-z
    return np.exp(1j * k * x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--segments", type=int, default=81)
    ap.add_argument("--step", type=float, default=0.005)
    ap.add_argument("--xrange", type=float, nargs=2, default=[-0.05, 0.60])
    ap.add_argument("--yrange", type=float, nargs=2, default=[-0.40, 0.40])
    ap.add_argument("--block", type=int, default=2, help="columns per block of the 1-bit gradient")
    ap.add_argument("--test", action="store_true", help="small grid, only checks total-vs-scattered and polarisation")
    a = ap.parse_args()

    geo = json.load(open(a.geometry))
    centers = np.array(geo["centers_m"], float)
    length, radius, freq = geo["wire"]["length_m"], geo["wire"]["radius_m"], geo["frequency_hz"]
    k = 2 * np.pi * freq / C0
    lam = C0 / freq
    zplane = float(centers[:, 2].mean())
    cols = np.rint((centers[:, 1] - centers[:, 1].min()) / 0.028).astype(int)
    configs = {"off": np.zeros(len(centers), int),
               "gradient": ((cols // a.block) % 2).astype(int)}
    period = 2 * a.block * 0.028
    expected = np.degrees(np.arcsin(lam / period))
    print(f"lambda={lam*1e3:.2f} mm, gradient period={period*1e3:.0f} mm -> first-order angle {expected:.1f} deg", flush=True)

    xs = np.arange(a.xrange[0], a.xrange[1] + 1e-9, a.step)
    ys = np.arange(a.yrange[0], a.yrange[1] + 1e-9, a.step)
    if a.test:
        xs, ys = np.arange(-0.2, 0.3, 0.05), np.arange(-0.2, 0.21, 0.05)
    res = {"xs": xs, "ys": ys, "z": zplane, "k": k, "freq_hz": freq, "segments": a.segments,
           "expected_angle_deg": expected, "block_columns": a.block, "centers_m": centers,
           "wire_length_m": length, "pynec": PyNEC.__version__ if hasattr(PyNEC, "__version__") else "2.3.4"}
    for name, bits in configs.items():
        t0 = time.perf_counter()
        n = build(centers, length, radius, freq, a.segments, bits)
        f = near_field(n, xs, ys, zplane)
        print(f"{name}: near field in {time.perf_counter()-t0:.0f} s, points {f['Ez'].size}", flush=True)
        gx, gy = f["gx"], f["gy"]
        # NE after a plane-wave EX card returns the SCATTERED field only (checked: with the wires effectively open,
        # 1e9 ohm loads, the returned field is ~0.01 V/m, not the 1 V/m incident wave). The incident wave is analytic:
        # Ez_inc = exp(+j k x) (E_inc = 1 V/m, travelling along -x, phase 0 at x = 0).
        # Mask grid points within 1 mm of any wire.
        d = np.full(gx.shape, np.inf)
        for cx, cy, cz in centers:
            dz = np.maximum(np.abs(zplane - cz) - length / 2, 0.0)
            d = np.minimum(d, np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2 + dz ** 2))
        bad = d < 1e-3
        for c in "xyz":
            e = f["E" + c].copy()
            e[bad] = np.nan
            res[f"E{c}_scat_{name}"] = e
        res[f"bits_{name}"] = bits
        res["gx"], res["gy"] = gx, gy
        if a.test:
            print("  |Ez_scat| mean:", np.nanmean(np.abs(f["Ez"])), " max |Ex|,|Ey|:", np.abs(f["Ex"]).max(), np.abs(f["Ey"]).max())
    np.savez_compressed(a.out, **res)


if __name__ == "__main__":
    main()
