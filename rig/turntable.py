"""Make the STL files for a compact 7-inch record turntable.

Four parts, all printed without supports:
  platter.stl  - 176 mm disc with a centre pin for the 7.24 mm hole, no higher than a record is thick, so it
                 throws no shadow; it sits straight on a NEMA17 shaft (D-shaped, 5 mm);
  stand.stl    - holds the motor, shaft up; print it as it lies (plate on the bed, walls up), then turn it over;
  adapter.stl  - ring for singles with the big 38 mm hole; drop it over the pin;
  cap.stl      - instead of the adapter: a plug for the big hole with a thin disc on top that holds the record
                 down and covers the label, with numbered marker pockets for the merge; print it disc down.

Run:  python3 turntable.py   (needs manifold3d < 4 and numpy). All sizes are in mm.
Change SHAFT_HOLE_* if the platter is too tight or too loose on the shaft, CLEARANCE for the other holes."""
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, Manifold, OpType

SEGMENTS = 128
CLEARANCE = 0.15          # added to holes for a printed fit

# Record (7-inch single)
RECORD_DIAMETER = 175.0
SMALL_HOLE = 7.24         # centre hole of most European singles
BIG_HOLE = 38.2           # "jukebox" hole of many US singles

# Platter
PLATTER_DIAMETER = 176.0
PLATTER_THICKNESS = 6.0   # thick enough for a long grip on the shaft
PIN_HEIGHT = 1.5          # above the platter: no higher than the record (about 1.5 mm)
PIN_DIAMETER = 7.3          # from the fit test
PIN_FIT = 0.1             # hole on the pin: 0.1 mm play, snug
PIN_CAP = 0.6             # solid top of the pin over the shaft hole
SHAFT_GRIP = PLATTER_THICKNESS + PIN_HEIGHT - PIN_CAP   # how deep the shaft goes in

# NEMA17 motor
SHAFT_DIAMETER = 5.0      # shaft: 5 mm, 4.5 mm across the flat of the D
SHAFT_FLAT = 4.5
SHAFT_HOLE_DIAMETER = 5.1  # hole: 0.1 mm play for a snug push fit
SHAFT_HOLE_FLAT = 4.6      # from the flat to the opposite round side
SHAFT_LENGTH = 25.0        # from the motor's front face
PILOT_DIAMETER = 22.0      # round boss on the motor's front face
PILOT_HEIGHT = 2.0
HOLE_SPACING = 31.0
SCREW_HOLE = 3.4          # M3
SCREW_HEAD = 6.5          # counterbore so heads sit below the top
SCREW_SEAT = 4.0          # plate left under the screw heads; use M3 x 8 screws

# Stand
STAND_SIZE = 80.0
PLATTER_GAP = 1.0         # between the stand's top and the platter
# The plate hides the shaft: only the part that goes into the platter, plus
# the gap, sticks out above it.
PLATE_THICKNESS = SHAFT_LENGTH - SHAFT_GRIP - PLATTER_GAP
SCREW_HEAD_DEPTH = PLATE_THICKNESS - SCREW_SEAT
SHAFT_PASSAGE = 8.0
WALL_THICKNESS = 8.0
WALL_HEIGHT = 62.0        # room under the plate for motors up to about 60 mm
# The wall holes are narrower at the bottom, so M3 screws from under the
# holder's base (holder.py) cut their own thread there.
TAP_HOLE = 2.8
TAP_DEPTH = 15.0


def cylinder(height, diameter, z=0.0, x=0.0, y=0.0):
    return Manifold.cylinder(height, diameter / 2, circular_segments=SEGMENTS).translate((x, y, z))


def d_shaft_hole(depth):
    radius = SHAFT_HOLE_DIAMETER / 2
    circle = CrossSection.circle(radius, SEGMENTS)
    flat_x = SHAFT_HOLE_FLAT - radius   # the flat lies this far from the centre
    keep = CrossSection.square((radius + flat_x, 2 * radius)).translate((-radius, -radius))
    return circle.batch_boolean([circle, keep], OpType.Intersect).extrude(depth)


def platter():
    plate = cylinder(PLATTER_THICKNESS, PLATTER_DIAMETER)
    chamfer = 0.4             # helps the record drop on
    pin = cylinder(PIN_HEIGHT - chamfer, PIN_DIAMETER, z=PLATTER_THICKNESS)
    tip = Manifold.cylinder(chamfer, PIN_DIAMETER / 2, PIN_DIAMETER / 2 - chamfer,
                            circular_segments=SEGMENTS).translate((0, 0, PLATTER_THICKNESS + PIN_HEIGHT - chamfer))
    # notch on the rim marks 0 degrees
    notch = Manifold.cube((4.0, 3.0, PLATTER_THICKNESS + 2)).translate(
        (PLATTER_DIAMETER / 2 - 2.0, -1.5, -1))
    return plate + pin + tip - d_shaft_hole(SHAFT_GRIP) - notch


def stand():
    """Printed upside down: the plate (top of the stand) lies on the bed."""
    half = STAND_SIZE / 2
    body = Manifold.cube((STAND_SIZE, STAND_SIZE, PLATE_THICKNESS)).translate((-half, -half, 0))
    for side in (-1, 1):
        x = side * (half - WALL_THICKNESS / 2)
        wall = Manifold.cube((WALL_THICKNESS, STAND_SIZE, WALL_HEIGHT)).translate(
            (x - WALL_THICKNESS / 2, -half, PLATE_THICKNESS))
        body += wall
        for y in (-half + 10, half - 10):   # holes to screw the stand down (printed upside down)
            total = WALL_HEIGHT + PLATE_THICKNESS
            body -= cylinder(total - TAP_DEPTH + 1, SCREW_HOLE, z=-1, x=x, y=y)
            body -= cylinder(TAP_DEPTH + 1, TAP_HOLE, z=total - TAP_DEPTH, x=x, y=y)
    body -= cylinder(PLATE_THICKNESS + 2, SHAFT_PASSAGE, z=-1)
    body -= cylinder(PILOT_HEIGHT + 0.5 + 1, PILOT_DIAMETER + 0.5,
                     z=PLATE_THICKNESS - PILOT_HEIGHT - 0.5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * HOLE_SPACING / 2, sy * HOLE_SPACING / 2
            body -= cylinder(PLATE_THICKNESS + 2, SCREW_HOLE, z=-1, x=x, y=y)
            body -= cylinder(SCREW_HEAD_DEPTH + 1, SCREW_HEAD, z=-1, x=x, y=y)
    return body


ADAPTER_OUTER = BIG_HOLE - 0.3 + 0.5   # 38.4 mm


def adapter():
    height = PIN_HEIGHT       # no higher than the record either
    return (cylinder(height, ADAPTER_OUTER)
            - cylinder(height + 2, PIN_DIAMETER + PIN_FIT, z=-1))   # snug on the pin


# Cap: the adapter's plug with a thin disc on top over the label.
CAP_DIAMETER = 84.0       # covers the label and stays inside the run-out
CAP_THICKNESS = 1.2       # thin, so its edge throws only a short shadow in grazing light
CAP_EDGE = 0.4            # the rim is chamfered down to this
CAP_PLUG_HEIGHT = 1.2     # less than the record (about 1.5 mm), so the disc rests on it
# Markers on top of the cap, for the merge: they turn with the record, so each
# photo's real angle and centre can be measured from them. 24 fine dots, one
# every 15 degrees, each with its number 0-23 (number x 15 = angle) in simple
# 7-segment digits that read from above, top of the digit outward. Pockets
# 0.6 mm deep: change to white filament at 0.6 mm in the slicer (or paint them).
MARK_DEPTH = 0.6
MARK_DOTS = 24
MARK_DOT = 1.5            # dot diameter
MARK_RADIUS = 39.8        # circle of the dots
MARK_TEXT_RADIUS = 35.0   # middle of the numbers
MARK_DIGIT = (2.4, 4.0, 0.7)   # digit width, height, stroke
MARK_DIGIT_GAP = 0.8
SEGMENTS_OF = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
               "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}

def number_outline(text):
    """`text` in 7-segment digits, centred on (0, 0), reading along +x, top at +y."""
    w, h, t = MARK_DIGIT
    boxes = {"a": (0, h - t, w, h), "d": (0, 0, w, t), "g": (0, h / 2 - t / 2, w, h / 2 + t / 2),
             "f": (0, h / 2, t, h), "b": (w - t, h / 2, w, h), "e": (0, 0, t, h / 2),
             "c": (w - t, 0, w, h / 2)}
    total = len(text) * w + (len(text) - 1) * MARK_DIGIT_GAP
    parts = []
    for i, digit in enumerate(text):
        x0 = -total / 2 + i * (w + MARK_DIGIT_GAP)
        for seg in SEGMENTS_OF[digit]:
            x1, y1, x2, y2 = boxes[seg]
            parts.append(CrossSection.square((x2 - x1, y2 - y1)).translate((x0 + x1, y1 - h / 2)))
    return CrossSection.batch_boolean(parts, OpType.Add)


def cap():
    """In use: plug from z=0 up into the record's hole, disc on top of it."""
    chamfer = CAP_THICKNESS - CAP_EDGE
    plug = cylinder(CAP_PLUG_HEIGHT + 0.01, ADAPTER_OUTER)
    disc = cylinder(CAP_EDGE, CAP_DIAMETER, z=CAP_PLUG_HEIGHT)
    rim = Manifold.cylinder(chamfer, CAP_DIAMETER / 2, CAP_DIAMETER / 2 - chamfer,
                            circular_segments=SEGMENTS).translate((0, 0, CAP_PLUG_HEIGHT + CAP_EDGE))
    bore = cylinder(CAP_PLUG_HEIGHT + CAP_THICKNESS + 2, PIN_DIAMETER + PIN_FIT, z=-1)
    top = CAP_PLUG_HEIGHT + CAP_THICKNESS
    marks = []
    for k in range(MARK_DOTS):
        degrees = 360.0 * k / MARK_DOTS
        angle = np.deg2rad(degrees)
        marks.append(cylinder(MARK_DEPTH + 1, MARK_DOT, z=top - MARK_DEPTH,
                              x=MARK_RADIUS * np.cos(angle), y=MARK_RADIUS * np.sin(angle)))
        label = (number_outline(str(k)).rotate(degrees - 90.0)
                 .translate((MARK_TEXT_RADIUS * np.cos(angle), MARK_TEXT_RADIUS * np.sin(angle))))
        marks.append(label.extrude(MARK_DEPTH + 1).translate((0, 0, top - MARK_DEPTH)))
    return (plug + disc + rim) - bore - Manifold.batch_boolean(marks, OpType.Add)


def cap_for_printing():
    """Disc on the bed, plug up: no supports."""
    solid = cap().rotate((180, 0, 0))
    return solid.translate((0, 0, -solid.bounding_box()[2]))


def write_stl(solid, path):
    mesh = solid.to_mesh()
    vertices = np.asarray(mesh.vert_properties)[:, :3].astype(np.float32)
    triangles = np.asarray(mesh.tri_verts)
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    records = np.zeros(len(triangles), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)),
                                              ("attribute", "<u2")])
    records["normal"] = normals
    records["corners"] = corners
    with open(path, "wb") as f:
        f.write(f"{path.stem}, made by rig/turntable.py".encode().ljust(80, b" "))
        f.write(np.uint32(len(triangles)).tobytes())
        f.write(records.tobytes())


if __name__ == "__main__":
    out = Path(__file__).parent / "stl"
    out.mkdir(exist_ok=True)
    for name, make in (("platter", platter), ("stand", stand), ("adapter", adapter), ("cap", cap_for_printing)):
        solid = make()
        write_stl(solid, out / f"{name}.stl")
        low, high = np.array(solid.bounding_box()).reshape(2, 3)
        size = " x ".join(f"{v:.1f}" for v in high - low)
        print(f"{name}.stl: {size} mm, {solid.volume() / 1000:.1f} cm3")
