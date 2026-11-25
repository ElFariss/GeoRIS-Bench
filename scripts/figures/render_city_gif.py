"""Render the GeoRIS-Bench city scene (one user-generator preview case) with ParaView (pvpython).

  flatpak run --command=pvpython org.paraview.ParaView --force-offscreen-rendering \
      scripts/figures/render_city_gif.py <export_dir> <frames_dir> [--frames 120]

<export_dir> is the output of scripts/export_case_paraview.py for one case (terrain.vts, buildings.vtp, sites.vtp,
paths.vtp, users.pvd). The camera makes a partial orbit around the scene while the users move along their paths.
Assemble the GIF with ffmpeg (see scripts/figures/README.md).
"""
import argparse
import json
import math
import os

from paraview.simple import *  # noqa
from vtkmodules.vtkCommonCore import vtkPoints  # noqa
from vtkmodules.vtkCommonDataModel import vtkPolyData  # noqa
from vtkmodules.vtkRenderingCore import vtkCoordinate

ap = argparse.ArgumentParser()
ap.add_argument("export_dir")
ap.add_argument("outdir")
ap.add_argument("--frames", type=int, default=120)
ap.add_argument("--size", type=int, nargs=2, default=[1720, 960])
ap.add_argument("--az", type=float, nargs=2, default=[-40.0, 50.0], help="camera azimuth sweep, degrees")
ap.add_argument("--elev", type=float, default=33.0)
ap.add_argument("--dist", type=float, default=880.0)
ap.add_argument("--title", default="GeoRIS-Bench — Rotterdam (LoD2 3DBAG + AHN terrain)")
ap.add_argument("--still", type=int, default=-1)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
d = os.path.abspath(a.export_dir)
DARK = [0.1, 0.1, 0.12]

view = CreateView("RenderView")
view.ViewSize = a.size
view.Background = [1, 1, 1]
view.UseColorPaletteForBackground = 0
view.OrientationAxesVisibility = 0
view.CameraViewAngle = 28

# --- terrain (coloured by elevation; no-data cells hidden)
t0 = OpenDataFile(os.path.join(d, "terrain.vts"))
t = Threshold(Input=t0)
t.Scalars = ["POINTS", "valid"]
t.LowerThreshold, t.UpperThreshold = 0.5, 1.5
t.AllScalars = 1
td = Show(t, view)
ColorBy(td, ("POINTS", "elevation_m"))
elut = GetColorTransferFunction("elevation_m")
elut.ApplyPreset("Blues", True)
elut.RescaleTransferFunction(-4.0, 6.0)
td.Opacity = 1.0
td.SetScalarBarVisibility(view, True)
tb = GetScalarBar(elut, view)
tb.Title = "terrain elevation (m, AHN)"
tb.ComponentTitle = ""
tb.WindowLocation = "Any Location"
tb.Orientation = "Horizontal"
tb.Position = [0.03, 0.05]
tb.ScalarBarLength = 0.18
tb.ScalarBarThickness = 12
tb.TitleFontSize = 15
tb.LabelFontSize = 14
tb.TitleColor = tb.LabelColor = DARK
tb.RangeLabelFormat = "%-#4.1f"

# --- light ground plane under the terrain (fills the terrain no-data holes)
gp = Plane(Origin=[-60, -80, -5.6], Point1=[560, -80, -5.6], Point2=[-60, 580, -5.6])
gd = Show(gp, view)
gd.AmbientColor = gd.DiffuseColor = [0.93, 0.93, 0.92]
gd.ColorArrayName = ['POINTS', '']

# --- buildings: semi-transparent grey LoD2 footprints extruded to roof height
b = OpenDataFile(os.path.join(d, "buildings.vtp"))
bd = Show(b, view)
bd.ColorArrayName = ["POINTS", ""]
bd.AmbientColor = bd.DiffuseColor = [0.55, 0.57, 0.62]
bd.Opacity = 0.32

# --- user paths (faint)
p = OpenDataFile(os.path.join(d, "paths.vtp"))
pd = Show(p, view)
pd.ColorArrayName = ["POINTS", ""]
pd.AmbientColor = pd.DiffuseColor = [0.35, 0.35, 0.4]
pd.LineWidth = 1.0
pd.Opacity = 0.45

# --- BS / RIS: spheres, BS-RIS tube, text labels
s = OpenDataFile(os.path.join(d, "sites.vtp"))
s.UpdatePipeline()
sdata = servermanager.Fetch(s)
site_xyz = [sdata.GetPoint(i) for i in range(2)]
site_col = {0: [0.05, 0.20, 0.95], 1: [0.85, 0.10, 0.60]}
site_name = {0: "BS", 1: "RIS"}
for i, rad in ((0, 11.0), (1, 10.0)):
    sp = Sphere(Center=list(site_xyz[i]), Radius=rad, ThetaResolution=32, PhiResolution=32)
    sd = Show(sp, view)
    sd.AmbientColor = sd.DiffuseColor = site_col[i]
    sd.ColorArrayName = ["POINTS", ""]
line = Show(Tube(Input=PassArrays(Input=s, PointDataArrays=[]), Radius=1.5, NumberofSides=10), view)
line.AmbientColor = line.DiffuseColor = [0.15, 0.15, 0.5]
line.ColorArrayName = ["POINTS", ""]

# --- users: points coloured by BS-link class
u = OpenDataFile(os.path.join(d, "users.pvd"))
ud = Show(u, view)
ColorBy(ud, ("POINTS", "bs_link"))
ud.SetRepresentationType("Points")
ud.PointSize = 18
ud.RenderPointsAsSpheres = 1
lut = GetColorTransferFunction("bs_link")
lut.InterpretValuesAsCategories = 1
lut.Annotations = ["0", "LOS to BS", "1", "NLOS, RIS reflection candidate", "2", "NLOS"]
lut.IndexedColors = [0.05, 0.75, 0.25, 1.00, 0.55, 0.00, 0.85, 0.05, 0.10]
ud.SetScalarBarVisibility(view, True)
lb = GetScalarBar(lut, view)
lb.Title = "user link class"
lb.ComponentTitle = ""
lb.WindowLocation = "Any Location"
lb.Position = [0.78, 0.05]
lb.ScalarBarLength = 0.20
lb.TitleFontSize = 18
lb.LabelFontSize = 16
lb.TitleColor = lb.LabelColor = DARK
lb.DrawNanAnnotation = 0

tm = GetTimeKeeper().TimeValues if False else None
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
times = list(u.TimestepValues)
tmax = times[-1]

meta = {}
try:
    ci = json.load(open(os.path.join(d, "origin.txt")))
    meta["crs"] = ci.get("crs")
except Exception:
    pass


def text(label, pos, size, bold=False, color=DARK):
    tx = Text(Text=label)
    x = Show(tx, view)
    x.FontSize = size
    x.Bold = int(bold)
    x.Color = color
    x.WindowLocation = "Any Location"
    x.Position = pos
    x.Justification = "Left"
    return tx, x


text(a.title, [0.02, 0.945], 26, bold=True)
clock, _ = text("", [0.02, 0.90], 20)
lbl = {i: text(site_name[i], [0.5, 0.5], 32, bold=True, color=site_col[i]) for i in (0, 1)}

# first render resets the camera; set ours afterwards
Render(view)
centre = [245.0, 205.0, 15.0]
n = a.frames
coord = vtkCoordinate()
coord.SetCoordinateSystemToWorld()
renderer = view.GetRenderer()
for k in range(n):
    if a.still >= 0 and k != a.still:
        continue
    f = k / max(n - 1, 1)
    az = math.radians(a.az[0] + f * (a.az[1] - a.az[0]))
    el = math.radians(a.elev)
    view.CameraFocalPoint = centre
    view.CameraPosition = [centre[0] + a.dist * math.cos(el) * math.sin(az),
                           centre[1] - a.dist * math.cos(el) * math.cos(az),
                           centre[2] + a.dist * math.sin(el)]
    view.CameraViewUp = [0, 0, 1]
    tt = f * tmax
    scene.AnimationTime = tt
    view.ViewTime = tt
    clock.Text = f"case 15 (natural): 36 users, 23 moving, BS-RIS 107 m     t = {tt:4.1f} s"
    Render(view)
    W, H = a.size
    for i in (0, 1):
        coord.SetValue(site_xyz[i][0], site_xyz[i][1], site_xyz[i][2] + 16.0)
        dx, dy = coord.GetComputedDoubleDisplayValue(renderer)[:2]
        lbl[i][1].Position = [(dx - 20 * (len(site_name[i]))) / W, dy / H]
    Render(view)
    SaveScreenshot(os.path.join(a.outdir, f"frame_{k:03d}.png"), view, ImageResolution=a.size)
print("done", n)
