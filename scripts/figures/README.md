# README figures

Two ParaView-rendered GIFs in `docs/figures/`: `georis-city.gif` and `georis-nec-field.gif` (plus a still PNG of each).
Both are rendered by `pvpython` (ParaView 6.1.0, flatpak `org.paraview.ParaView`); the field data of the second one is
computed with PyNEC. Intermediates go in a scratch dir `$W` (outside the repo, must be visible to the flatpak, e.g. under `$HOME`).

```
PV="flatpak run --command=pvpython org.paraview.ParaView --force-offscreen-rendering"
W=$HOME/figs-work; mkdir -p $W
```

The flatpak sees `$HOME`. For other dirs (e.g. `/tmp/...`): `flatpak override --user --filesystem=<dir> org.paraview.ParaView`.

## 1. City scene (`georis-city.gif`)

Input: a v1.1 user-generator preview case (Rotterdam case `15-rotterdam-natural`: 36 users, 23 moving, BS-RIS 107 m,
9.06 s clip) from `outputs/previews/bench-users-v1.1/` (needs `pyarrow`).

```
python scripts/export_case_paraview.py outputs/previews/bench-users-v1.1 15-rotterdam-natural --out $W/paraview --every 3
$PV scripts/figures/render_city_gif.py $W/paraview/15-rotterdam-natural $W/city_frames --frames 72
ffmpeg -y -framerate 12 -i $W/city_frames/frame_%03d.png -vf "scale=800:h=-1:flags=lanczos,palettegen=max_colors=128:stats_mode=full" $W/pal.png
ffmpeg -y -framerate 12 -i $W/city_frames/frame_%03d.png -i $W/pal.png \
  -lavfi "[0:v]scale=800:h=-1:flags=lanczos[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle" -loop 0 docs/figures/georis-city.gif
```

72 frames, 12 fps, 6 s, 800 px wide. The camera makes a 90 degree orbit while the clip plays once.
The script labels the case in the on-screen caption as case 15; edit the `clock.Text` line for another case.

## 2. NEC-2 near field (`georis-nec-field.gif`)

Inputs: `bench/CoupledRIS-Bench/physics/array_64/geometry.json` (64 PEC wires, 24 mm, r = 50 um, 5.53 GHz).
`nec_nearfield_ris.py` mirrors `src/atomwise_ris/physics/nec.py` (extended thin-wire kernel, free space, 81 segments per
wire, 1-bit loads `1-10.799j` / `1+129.201j` ohm on the centre segment), excites with an EX type-1 plane wave from +x
(theta = 90, phi = 0, eta = 0, E parallel to the wires) and writes the SCATTERED complex field on the plane
z = 1.0 m (between the two wire rows), 5 mm grid, x in [-0.05, 0.60] m, y in [-0.4, 0.4] m.
Two configurations: all bits 0, and bits `0 0 1 1 0 0 1 1` along y (period 112 mm -> first-order angle asin(lambda/112 mm) = 28.9 deg).

Environment (needs PyNEC, not available in the repo venv):

```
uv venv --python 3.11 ~/nec-viz-venv && uv pip install --python ~/nec-viz-venv/bin/python PyNEC==2.3.4 numpy
```

```
~/nec-viz-venv/bin/python scripts/figures/nec_nearfield_ris.py \
    --geometry bench/CoupledRIS-Bench/physics/array_64/geometry.json --out $W/nec_field.npz --segments 81 --step 0.005   # ~1 min
$PV scripts/figures/render_nec_gif.py $W/nec_field.npz $W/nec_frames --steps 36
# 36 phase steps = one RF period; repeat it twice for a 6 s loop
mkdir -p $W/nec_seq; for r in 0 1; do for i in $(seq 0 35); do cp $W/nec_frames/frame_$(printf %03d $i).png $W/nec_seq/f_$(printf %03d $((r*36+i))).png; done; done
ffmpeg -y -framerate 12 -i $W/nec_seq/f_%03d.png -vf "scale=820:h=-1:flags=lanczos,palettegen=max_colors=64:stats_mode=diff" $W/pal.png
ffmpeg -y -framerate 12 -i $W/nec_seq/f_%03d.png -i $W/pal.png \
  -lavfi "[0:v]scale=820:h=-1:flags=lanczos[x];[x][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle" -loop 0 docs/figures/georis-nec-field.gif
```

Notes: PyNEC `ne_card` returns only the scattered field for plane-wave excitation (checked against open-circuit wires);
the incident wave would be `exp(+j k x)` V/m. The panel is drawn as the row of wire cross-sections; screen-up is the
panel normal x and screen-right is y. A 1-bit 0/pi gradient has no preferred side, so both +/- first-order lobes appear
(unequal here because the 8-column pattern is not mirror-symmetric); the 0 degree specular lobe does not vanish.
This is an isolated free-space PEC wire array, not a calibrated PCB.

## Figure 2: NEC-2 impedance matrices (`docs/figures/zris-structure.png`)

Plain matplotlib, needs `h5py`:

```bash
python scripts/figures/plot_zris.py bench/CoupledRIS-Bench/physics docs/figures/zris-structure.png
```
