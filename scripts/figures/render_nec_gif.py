"""Render the NEC-2 near-field animation with ParaView (pvpython).

  flatpak run --command=pvpython org.paraview.ParaView --force-offscreen-rendering \
      scripts/figures/render_nec_gif.py nec_field.npz frames_dir [--steps 30]

Reads the npz written by nec_nearfield_ris.py, animates Re(Ez_scat * exp(j w t)) over one RF period for two
panels (all bits 0 vs 1-bit phase gradient) and writes PNG frames. Top-down view: screen-up = panel normal x,
screen-right = y; the panel is the row of wire dots at the bottom of each plane. Assemble the GIF with ffmpeg
(see scripts/figures/README.md).
"""
import argparse
import os

import numpy as np
from paraview import servermanager as sm
from paraview.simple import *  # noqa
from vtkmodules.util import numpy_support as ns
from vtkmodules.vtkCommonDataModel import vtkImageData, vtkPolyData
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("outdir")
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--vmax", type=float, default=0.8)
ap.add_argument("--size", type=int, nargs=2, default=[1720, 940])
ap.add_argument("--still", type=int, default=-1, help="only render this phase index")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

d = np.load(a.npz)
xs, ys = d["xs"], d["ys"]
nx, ny = len(xs), len(ys)
centers = d["centers_m"]
fields = {n: d[f"Ez_scat_{n}"].reshape(ny, nx) for n in ("off", "gradient")}  # NEC order: x fastest
bits = {n: d[f"bits_{n}"] for n in ("off", "gradient")}
OFFSET = {"off": -0.55, "gradient": 0.55}  # screen-horizontal centre of each panel (y -> u)
BG = [1, 1, 1]
DARK = [0.1, 0.1, 0.12]

view = CreateView("RenderView")
view.ViewSize = a.size
view.Background = BG
view.UseColorPaletteForBackground = 0
view.OrientationAxesVisibility = 0
view.CameraParallelProjection = 1
view.EnableRenderOnInteraction = 0

lut = GetColorTransferFunction("Ez")
lut.ApplyPreset("Cool to Warm", True)
lut.RescaleTransferFunction(-a.vmax, a.vmax)
lut.AutomaticRescaleRangeMode = "Never"
GetOpacityTransferFunction("Ez").RescaleTransferFunction(-a.vmax, a.vmax)

# Image data per panel: display coords (u = y + offset, v = x), z = 0.
imgs, producers = {}, {}
for n in fields:
    img = vtkImageData()
    img.SetDimensions(ny, nx, 1)
    img.SetOrigin(ys[0] + OFFSET[n], xs[0], 0.0)
    img.SetSpacing(ys[1] - ys[0], xs[1] - xs[0], 1.0)
    img.GetPointData().SetScalars(ns.numpy_to_vtk(np.zeros(nx * ny, np.float32), deep=True))
    img.GetPointData().GetScalars().SetName("Ez")
    tp = TrivialProducer(registrationName=f"plane_{n}")
    tp.GetClientSideObject().SetOutput(img)
    disp = Show(tp, view)
    disp.Representation = "Surface"
    ColorBy(disp, ("POINTS", "Ez"))
    disp.LookupTable = lut
    disp.Interpolation = "Gouraud"
    disp.Ambient, disp.Diffuse = 1.0, 0.0  # flat colours, no lighting
    disp.SetScalarBarVisibility(view, False)
    imgs[n], producers[n] = img, tp


def write_vti(path):
    from vtkmodules.vtkIOXML import vtkXMLImageDataWriter
    w = vtkXMLImageDataWriter()
    w.SetFileName(path)
    w.SetInputData(imgs["gradient"])
    w.Write()


def set_phase(phi):
    for n, f in fields.items():
        v = np.real(f * np.exp(1j * phi)).astype(np.float32).T.ravel()  # VTK order: y (screen-u) fastest
        v = np.nan_to_num(v)
        arr = imgs[n].GetPointData().GetScalars()
        arr.DeepCopy(ns.numpy_to_vtk(v, deep=True))
        arr.SetName("Ez")
        imgs[n].Modified()
        producers[n].MarkModified(producers[n])


# Wires: 64 PEC wires (length 24 mm) as tubes; top-down they appear as dots (colour = load state).
def wire_polydata(n):
    pts, lines, bitarr = vtkPoints(), vtkCellArray(), []
    for (cx, cy, cz), b in zip(centers, bits[n]):
        i = pts.GetNumberOfPoints()
        pts.InsertNextPoint(cy + OFFSET[n], cx, -0.012)
        pts.InsertNextPoint(cy + OFFSET[n], cx, +0.012)
        lines.InsertNextCell(2)
        lines.InsertCellPoint(i)
        lines.InsertCellPoint(i + 1)
        bitarr += [float(b)] * 2
    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    arr = ns.numpy_to_vtk(np.array(bitarr, np.float32), deep=True)
    arr.SetName("bit")
    pd.GetPointData().SetScalars(arr)
    return pd


blut = GetColorTransferFunction("bit")
blut.InterpretValuesAsCategories = 1
blut.Annotations = ["0", "bit 0", "1", "bit 1"]
blut.IndexedColors = [0.25, 0.25, 0.28, 0.1, 0.65, 0.35]
for n in fields:
    wp = TrivialProducer(registrationName=f"wires_{n}")
    wp.GetClientSideObject().SetOutput(wire_polydata(n))
    t = Tube(Input=wp, Radius=0.0055, NumberofSides=14, Capping=1)
    td = Show(t, view)
    ColorBy(td, ("POINTS", "bit"))
    td.LookupTable = blut
    td.Ambient, td.Diffuse = 1.0, 0.0
    td.SetScalarBarVisibility(view, False)

# Incident-wave arrow: plane wave travelling along -x (screen-down) toward each panel.
for n in fields:
    ar = Arrow(registrationName=f"inc_{n}", TipResolution=24, ShaftResolution=24, TipRadius=0.045, ShaftRadius=0.014, TipLength=0.30)
    tr = Transform(Input=ar)
    tr.Transform = "Transform"
    tr.Transform.Rotate = [0, 0, -90]
    tr.Transform.Scale = [0.20, 0.20, 0.20]
    tr.Transform.Translate = [OFFSET[n] + 0.0, 0.79, 0.02]
    td = Show(tr, view)
    td.AmbientColor = td.DiffuseColor = [0.15, 0.15, 0.15]
    td.Ambient, td.Diffuse = 1.0, 0.0


def text(label, loc=None, size=16, pos=None, justify="Center", color=DARK, bold=False):
    t = Text(registrationName=label[:20], Text=label)
    td = Show(t, view)
    td.FontSize = size
    td.Color = color
    td.Bold = int(bold)
    td.Justification = justify
    if loc:
        td.WindowLocation = loc
    else:
        td.WindowLocation = "Any Location"
        td.Position = pos
    return t


text("NEC-2, 64-wire 1-bit RIS, 5.53 GHz, plane wave at broadside — scattered E_z", "Upper Center", 26, bold=True)
text("(a) all bits 0 (OFF): specular beam at 0\u00b0", None, 22, pos=[0.117, 0.145])
text("(b) bits 0 0 1 1 0 0 1 1: beams at \u00b129\u00b0", None, 22, pos=[0.648, 0.145])
text("incident plane wave, travelling along \u2212x, E along the wires (z)", None, 20, pos=[0.343, 0.89])
text("screen: x (panel normal) up, y right;  panel = row of wire cross-sections", None, 16, pos=[0.28, 0.012], color=[0.35, 0.35, 0.4])
# scalar bar
sb = GetScalarBar(lut, view)
sb.Title = "Re(E_z e^{jωt}), V/m  (1 V/m incident)"
sb.ComponentTitle = ""
sb.Orientation = "Horizontal"
sb.WindowLocation = "Any Location"
sb.Position = [0.33, 0.065]
sb.ScalarBarLength = 0.34
sb.ScalarBarThickness = 14
sb.TitleFontSize = 18
sb.LabelFontSize = 16
sb.TitleColor = sb.LabelColor = DARK
sb.RangeLabelFormat = "%-#6.2f"
sb.Visibility = 1
# Wire legend
bar = GetScalarBar(blut, view)
bar.Title = "wire load"
bar.ComponentTitle = ""
bar.WindowLocation = "Any Location"
bar.Position = [0.90, 0.80]
bar.ScalarBarLength = 0.14
bar.TitleFontSize = 16
bar.LabelFontSize = 15
bar.TitleColor = bar.LabelColor = DARK
bar.Visibility = 1

Render(view)  # first render auto-resets the camera; set ours afterwards
# camera: parallel, screen-up = +x (display v), centred between the panels
view.CameraPosition = [0.0, 0.285, 5.0]
view.CameraFocalPoint = [0.0, 0.285, 0.0]
view.CameraViewUp = [0.0, 1.0, 0.0]
view.CameraParallelScale = 0.57
view.CameraParallelProjection = 1

lut.RescaleTransferFunction(-a.vmax, a.vmax)
print('parallel scale', view.CameraParallelScale, view.ViewSize)
steps = a.steps
for i in range(steps):
    if a.still >= 0 and i != a.still:
        continue
    set_phase(2 * np.pi * i / steps)
    Render(view)
    SaveScreenshot(os.path.join(a.outdir, f"frame_{i:03d}.png"), view, ImageResolution=a.size, TransparentBackground=0)
print("done", steps)
