"""Make the STL files for the camera holder.

The holder keeps the camera above the turntable, parallel to the record, at a height set by stacked blocks:

  holder_base.stl      plate under the stand, with the first 100 mm of the column built in; four M3 screws
                       from underneath hold the stand (stand.stl from turntable.py)
  holder_riser.stl     column block, 100 mm
  holder_riser_60.stl  column block, 60 mm
  holder_spacer_40/20/10/5.stl   column blocks
  holder_shim_2/1.stl  thin plates for the last millimetres
  holder_arm.stl       sits on top of the column and reaches over the pin
  holder_arm_zoom.stl  shorter: lens over the middle of the grooves (65 mm from the pin)
  holder_camera.stl    plate with four standoffs for the Camera Module 3 Wide; screws under the arm's end
                       with two M3 screws in slots
  fit_test.stl         small test print for the clearances

An M3 threaded rod (about 300 mm) runs through the middle of every part and clamps the column. Every column
block has two pegs on top (one round, one square) and matching sockets underneath.
Distance from the lens to the record = column height - 105 mm (`lens_to_record`).

Run:  python3 holder.py   (needs manifold3d < 4 and numpy). Sizes in mm.
Camera sizes are from the official drawing (Raspberry Pi RP-008155)."""
from pathlib import Path

import numpy as np
from manifold3d import Manifold

import turntable as tt
from turntable import cylinder, write_stl

FIT = 0.2                  # clearance around the stand's walls inside the ridges
SOCKET_FIT = 0.1           # peg in socket, from the fit test

# --- heights, from the base plate's top face (z = 0) -----------------------
STAND_HEIGHT = tt.PLATE_THICKNESS + tt.WALL_HEIGHT                  # 79.1
RECORD_TOP = STAND_HEIGHT + tt.PLATTER_GAP + tt.PLATTER_THICKNESS + tt.PIN_HEIGHT

# --- camera (Camera Module 3 Wide, RP-008155) ------------------------------
BOARD_W, BOARD_H, BOARD_T = 25.0, 23.862, 1.12
HOLES_UV = [(2.0, 2.0), (23.0, 2.0), (2.0, 14.5), (23.0, 14.5)]     # from the bottom-left corner
LENS_UV = (12.5, 14.4)
LENS_TIP = 8.3             # in front of the board
STANDOFF = 4.0             # clears the parts on the back (about 2.6 mm)
CAMERA_PLATE = 4.0
M2_TAP = 1.7               # M2 screw cuts its own thread in the plastic
M3_HOLE = 3.4

# The board's bottom edge (with the cable) faces the column (+x); the lens
# centre lies on the pin's axis (x = y = 0).
def board_to_xy(u, v):
    return LENS_UV[1] - v, u - LENS_UV[0]


# lens to record = column top - drop
DROP = CAMERA_PLATE + STANDOFF + BOARD_T + LENS_TIP + RECORD_TOP


def lens_to_record(column_height):
    return column_height - DROP


# --- column -------------------------------------------------------------------
COLUMN_X = 110.0           # pin to column centre; the platter's radius is 88
BLOCK = 30.0               # column blocks are 30 x 30 mm
PEG = 6.0
PEG_HEIGHT = 4.0
PEG_OFFSET = 8.0           # round peg at -8, square peg at +8 along x
RISER = 100.0
BASE_RISER = 100.0         # built into the base
LOW_RISER = 60.0           # for the zoom arm: brings the camera closer
# M3 threaded rod through the middle of the whole column, clamped by a nut in
# a hex pocket under the base and one on top of the arm.
ROD_HOLE = 3.4              # lets an M3 rod slide
NUT_ACROSS_FLATS = 5.7      # from the fit test
NUT_DEPTH = 3.0
SPACERS = (40.0, 20.0, 10.0, 5.0)
SHIMS = (2.0, 1.0)

# --- base -------------------------------------------------------------------
BASE_T = 6.0
RIDGE_H = 2.0              # ridge around the stand's walls
RIDGE_W = 1.6
HEAD_D = 6.5               # M3 cap screw head, sunk into the underside
HEAD_DEPTH = 3.4


def pegs(z):
    round_peg = cylinder(PEG_HEIGHT - 0.5, PEG, z=z, x=-PEG_OFFSET) + Manifold.cylinder(
        0.5, PEG / 2, PEG / 2 - 0.5, circular_segments=tt.SEGMENTS).translate((-PEG_OFFSET, 0, z + PEG_HEIGHT - 0.5))
    square_peg = Manifold.cube((PEG, PEG, PEG_HEIGHT)).translate((PEG_OFFSET - PEG / 2, -PEG / 2, z))
    return round_peg + square_peg


def sockets(z=-1.0, depth=PEG_HEIGHT + 0.4):
    f = SOCKET_FIT
    return (cylinder(depth + 1, PEG + 2 * f, z=z, x=-PEG_OFFSET)
            + Manifold.cube((PEG + 2 * f, PEG + 2 * f, depth + 1)).translate(
                (PEG_OFFSET - PEG / 2 - f, -PEG / 2 - f, z)))


def rod_hole(height, x=0.0):
    return cylinder(height + 20, ROD_HOLE, z=-10, x=x)


def nut_pocket(x, z):
    """Hex pocket for an M3 nut, from z up by NUT_DEPTH."""
    return Manifold.cylinder(NUT_DEPTH, NUT_ACROSS_FLATS / np.sqrt(3), circular_segments=6).translate((x, 0, z))


def block(height):
    body = Manifold.cube((BLOCK, BLOCK, height)).translate((-BLOCK / 2, -BLOCK / 2, 0))
    return body + pegs(height) - sockets() - rod_hole(height)


def shim(thickness):
    plate = Manifold.cube((BLOCK, BLOCK, thickness)).translate((-BLOCK / 2, -BLOCK / 2, 0))
    return plate - sockets(z=-1, depth=thickness + 1) - rod_hole(thickness)


def base():
    """Plate under the stand and the column (top face at z = 0). A low ridge
    around each of the stand's walls puts the stand in one place; four M3
    screws from underneath go up into the walls' holes, their heads sunk into
    the plate's underside."""
    half = tt.STAND_SIZE / 2
    plate = (Manifold.cube((2 * half + 12, 2 * half + 12, BASE_T)).translate((-half - 6, -half - 6, -BASE_T))
             + Manifold.cube((COLUMN_X + BLOCK / 2 + 3 - half, 40, BASE_T)).translate((half, -20, -BASE_T)))
    for side in (-1, 1):                         # ridge around each wall's footprint
        x0 = half - tt.WALL_THICKNESS if side > 0 else -half
        inner = Manifold.cube((tt.WALL_THICKNESS + 2 * FIT, tt.STAND_SIZE + 2 * FIT, RIDGE_H + 2)).translate(
            (x0 - FIT, -half - FIT, -1))
        outer = Manifold.cube((tt.WALL_THICKNESS + 2 * FIT + 2 * RIDGE_W, tt.STAND_SIZE + 2 * FIT + 2 * RIDGE_W,
                               RIDGE_H)).translate((x0 - FIT - RIDGE_W, -half - FIT - RIDGE_W, 0))
        plate += outer - inner
        for y in (-half + 10, half - 10):        # screws up into the wall's holes
            x = side * (half - tt.WALL_THICKNESS / 2)
            plate -= cylinder(BASE_T + 2, M3_HOLE, z=-BASE_T - 1, x=x, y=y)
            plate -= cylinder(HEAD_DEPTH + 1, HEAD_D, z=-BASE_T - 1, x=x, y=y)
    # the first riser is part of the base: one joint fewer
    plate += (Manifold.cube((BLOCK, BLOCK, BASE_RISER)).translate((-BLOCK / 2, -BLOCK / 2, 0))
              + pegs(BASE_RISER)).translate((COLUMN_X, 0, 0))
    plate -= rod_hole(BASE_T + BASE_RISER, x=COLUMN_X)   # rod, nut sunk into the underside
    plate -= nut_pocket(COLUMN_X, -BASE_T - 0.01)
    # holes to screw the base to the box floor (M3, heads on top)
    for x, y in ((0, -half - 3), (0, half + 3), (COLUMN_X - 30, -14), (COLUMN_X - 30, 14)):
        plate -= cylinder(BASE_T + 2, M3_HOLE, z=-BASE_T - 1, x=x, y=y)
    return plate


ARM_T = 12.0
ARM_W = 22.0
ARM_END = -28.0            # the arm reaches 28 mm past the lens
ZOOM_LENS_X = 65.0         # zoom arm: lens over the middle of the grooves, 3/4 of the radius
MID_LENS_X = ZOOM_LENS_X / 2   # used for the scans: half way between the long and the zoom arm's lens position;
                               # the plate holes for it were drilled by hand into the long arm
CAMERA_PLATE_W = 30.0
PLATE_SCREWS_X = (-19.0, 21.0)


def arm(lens_x=0.0):
    """Sits on top of the column; bottom face at z = 0 here. The camera's lens
    ends up over x = lens_x (0: over the pin; ZOOM_LENS_X: over the grooves)."""
    end = lens_x + ARM_END
    beam = Manifold.cube((COLUMN_X - end, ARM_W, ARM_T)).translate((end, -ARM_W / 2, 0))
    head = Manifold.cube((BLOCK, BLOCK, ARM_T)).translate((COLUMN_X - BLOCK / 2, -BLOCK / 2, 0))
    body = beam + head - sockets().translate((COLUMN_X, 0, 0))
    body -= rod_hole(ARM_T, x=COLUMN_X)       # rod, nut sunk into the top
    body -= nut_pocket(COLUMN_X, ARM_T - NUT_DEPTH + 0.01)
    for x in (lens_x + px for px in PLATE_SCREWS_X):   # slots across the arm: ±3 mm sideways
        slot = (Manifold.cube((M3_HOLE, 6.0, ARM_T + 2)).translate((x - M3_HOLE / 2, -3.0, -1))
                + cylinder(ARM_T + 2, M3_HOLE, z=-1, x=x, y=-3.0) + cylinder(ARM_T + 2, M3_HOLE, z=-1, x=x, y=3.0))
        body -= slot
    return body


def camera_plate():
    """Hangs under the arm's end; top face (against the arm) at z = 0 here,
    standoffs pointing down. Printed upside down: top face on the bed."""
    x0, x1 = ARM_END + 0.5, PLATE_SCREWS_X[1] + 5.0
    plate = Manifold.cube((x1 - x0, CAMERA_PLATE_W, CAMERA_PLATE)).translate((x0, -CAMERA_PLATE_W / 2, -CAMERA_PLATE))
    for x in PLATE_SCREWS_X:                  # slots along the arm: ±3 mm
        slot = (Manifold.cube((6.0, M3_HOLE, CAMERA_PLATE + 2)).translate((x - 3.0, -M3_HOLE / 2, -CAMERA_PLATE - 1))
                + cylinder(CAMERA_PLATE + 2, M3_HOLE, z=-CAMERA_PLATE - 1, x=x - 3.0)
                + cylinder(CAMERA_PLATE + 2, M3_HOLE, z=-CAMERA_PLATE - 1, x=x + 3.0))
        plate -= slot
    for u, v in HOLES_UV:
        x, y = board_to_xy(u, v)
        plate += cylinder(STANDOFF, 4.5, z=-CAMERA_PLATE - STANDOFF, x=x, y=y)
        plate -= cylinder(CAMERA_PLATE + STANDOFF + 2, M2_TAP, z=-CAMERA_PLATE - STANDOFF - 1, x=x, y=y)
    return plate.rotate((180, 0, 0))         # print orientation: top face down


def fit_test():
    """Small print to find the clearances on your printer (about 30 minutes).

    A: plate with 4 socket pairs, play 0.0 / 0.1 / 0.2 / 0.3 mm (1 to 4 dots).
    B: peg block, the same pegs as the column blocks: try it in each pair.
    C: rod holes 3.2 / 3.4 / 3.6 mm (1 to 3 dots), each with a hex pocket on
       top for an M3 nut, 5.7 / 5.9 / 6.1 mm across flats.
    D: record pins 7.0 / 7.3 / 7.6 mm (1 to 3 dots), 3 mm high.
    """
    def dots(n, x, y):
        return [cylinder(1.0, 1.4, z=-0.6, x=x + 2.2 * i, y=y) for i in range(n)]

    def hex_pocket(across_flats, depth, x, y, z):
        return Manifold.cylinder(depth, across_flats / np.sqrt(3), circular_segments=6).translate((x, y, z))

    out = Manifold()
    # A: socket pairs
    a = Manifold.cube((76, 30, 7)).translate((0, 0, 0))
    for i, c in enumerate((0.0, 0.1, 0.2, 0.3)):
        x = 10 + 18 * i
        a -= cylinder(8, PEG + 2 * c, z=1.5, x=x, y=7)
        a -= Manifold.cube((PEG + 2 * c, PEG + 2 * c, 8)).translate((x - PEG / 2 - c, 23 - PEG / 2 - c, 1.5))
        for d in dots(i + 1, x - 2.2 * i / 2, 15):
            a -= d.translate((0, 0, 7))
    out += a
    # B: peg block (pegs 16 mm apart, as on the column blocks)
    b = Manifold.cube((14, 30, 6)).translate((82, 0, 0))
    b += cylinder(PEG_HEIGHT, PEG, z=6, x=89, y=7) + Manifold.cube((PEG, PEG, PEG_HEIGHT)).translate((89 - PEG / 2, 23 - PEG / 2, 6))
    out += b
    # C: rod holes with nut pockets
    c_ = Manifold.cube((50, 16, 6)).translate((0, 36, 0))
    for i, (hole, nut) in enumerate(((3.2, 5.7), (3.4, 5.9), (3.6, 6.1))):
        x = 9 + 16 * i
        c_ -= cylinder(8, hole, z=-1, x=x, y=44)
        c_ -= hex_pocket(nut, 3.0, x, 44, 3.01)
        for d in dots(i + 1, x - 2.2 * i / 2 - 4.5, 38.5):
            c_ -= d.translate((0, 0, 6))
    out += c_
    # D: record pins
    d_ = Manifold.cube((44, 16, 3)).translate((54, 36, 0))
    for i, pin in enumerate((7.0, 7.3, 7.6)):
        x = 62 + 14 * i
        d_ += cylinder(3.0, pin, z=3, x=x, y=46)
        for d in dots(i + 1, x - 2.2 * i / 2, 39):
            d_ -= d.translate((0, 0, 3))
    out += d_
    return out


def parts():
    out = {"base": base(), "riser": block(RISER), "riser_60": block(LOW_RISER), "arm": arm(),
           "arm_zoom": arm(ZOOM_LENS_X), "camera": camera_plate()}
    for h in SPACERS:
        out[f"spacer_{h:g}"] = block(h)
    for t in SHIMS:
        out[f"shim_{t:g}"] = shim(t)
    return out


if __name__ == "__main__":
    out = Path(__file__).parent / "stl"
    out.mkdir(exist_ok=True)
    write_stl(fit_test(), out / "fit_test.stl")
    for name, solid in parts().items():
        write_stl(solid, out / f"holder_{name}.stl")
        low, high = np.array(solid.bounding_box()).reshape(2, 3)
        print(f"holder_{name}.stl: {' x '.join(f'{v:.1f}' for v in high - low)} mm")
    for column in (2 * RISER, 2 * RISER + 45, 2 * RISER + 50, 2 * RISER + 78):
        print(f"column {column:.0f} mm -> lens to record {lens_to_record(column):.1f} mm")
