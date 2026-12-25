"""Generate the Heliostat Array. Coordinates and all lengths are in voxels.

The primary collector and secondary relay have independent gimbals. The focal
instrument has a real interior: section the barrel to see its stacked baffles,
detector and the gap under the segmented mirror.
"""
import itertools

import numpy as np

from common import write_scene

# IDs are also used by the viewer's emissive-material lookup.
PALETTE = {
    1: (24, 35, 51),     # graphite recess
    2: (41, 58, 72),     # gunmetal
    3: (66, 82, 91),     # weathered steel
    4: (115, 127, 125),  # titanium
    5: (188, 180, 151),  # porcelain shadow
    6: (234, 224, 190),  # ivory enamel
    7: (249, 242, 214),  # edge
    8: (107, 60, 35),    # dark bronze
    9: (172, 99, 45),    # copper
    10: (224, 151, 59),  # brass
    11: (250, 198, 102), # polished gold
    12: (143, 59, 39),   # oxide marking
    13: (229, 89, 42),   # vermilion marking
    14: (18, 45, 70),    # mirror undertone
    15: (36, 82, 124),   # cobalt
    16: (49, 112, 150),  # blue glass
    17: (67, 151, 175),  # aqua
    18: (109, 200, 201), # cyan reflection
    19: (154, 222, 209), # silver-green
    20: (77, 52, 48),    # carbon ceramic
    21: (40, 100, 103),  # petrol blue
    22: (113, 244, 241), # cold alignment LEDs
    23: (255, 157, 56),  # hot detector and navigation lights
    24: (255, 231, 163), # cabin light
}

SIZE = 240
CENTER = np.array([119.5, 119.5, 118.5])


def unit(v):
    """Return v scaled to length one."""
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


FRONT = unit((0.54, -0.78, 0.32))
RIGHT = unit(np.cross((0, 0, 1), FRONT))
UP = unit(np.cross(FRONT, RIGHT))


class Frame:
    """Local coordinate system for a part that is not aligned with the grid."""
    def __init__(self, origin, normal, x_hint=RIGHT):
        self.origin = np.asarray(origin, dtype=float)
        self.n = unit(normal)
        self.x = unit(x_hint - self.n * np.dot(self.n, x_hint))
        self.y = np.cross(self.n, self.x)

    def point(self, x, y, depth=0):
        return self.origin + x * self.x + y * self.y + depth * self.n

    def polar(self, radius, angle, depth=0):
        return self.point(radius * np.cos(angle), radius * np.sin(angle), depth)


def slabs(grid, frame, half_x, half_y, d_min, d_max):
    """Yield views of the grid around a part, with the local coordinates of their cells."""
    corners = np.array([frame.point(i, j, k) for i, j, k in itertools.product(
        (-half_x, half_x), (-half_y, half_y), (d_min, d_max))])
    low = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
    high = np.minimum(SIZE, np.ceil(corners.max(axis=0)).astype(int) + 1)
    x = np.arange(low[0], high[0], dtype=np.float32)[None, None, :] - frame.origin[0]
    y = np.arange(low[1], high[1], dtype=np.float32)[None, :, None] - frame.origin[1]
    for z0 in range(low[2], high[2], 12):
        z1 = min(z0 + 12, high[2])
        z = np.arange(z0, z1, dtype=np.float32)[:, None, None] - frame.origin[2]
        def component(v):
            return x * v[0] + y * v[1] + z * v[2]
        yield (grid[z0:z1, low[1]:high[1], low[0]:high[0]],
               component(frame.x), component(frame.y), component(frame.n))


def sector(a, start, end):
    """Test whether an angle in degrees lies between start and end, counterclockwise."""
    return ((a - start) % 360) < ((end - start) % 360)


def rod(grid, a, b, radius, material):
    """Draw a solid cylinder between two points."""
    a = np.asarray(a)
    direction = np.asarray(b) - a
    lo = np.maximum(0, np.floor(np.minimum(a, b) - radius).astype(int))
    hi = np.minimum(SIZE, np.ceil(np.maximum(a, b) + radius).astype(int) + 1)
    if np.any(hi <= lo):
        return
    z, y, x = np.ogrid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    ax, ay, az = x-a[0], y-a[1], z-a[2]
    dx, dy, dz = direction
    t = np.clip((ax*dx + ay*dy + az*dz) / np.dot(direction, direction), 0, 1)
    distance2 = (ax-t*dx)**2 + (ay-t*dy)**2 + (az-t*dz)**2
    grid[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]][distance2 <= radius**2] = material


def collector(grid, f):
    """Outer ring with the mirrors."""
    for dst, x, y, d in slabs(grid, f, 107, 107, -8, 8):
        r = np.hypot(x, y)
        a = (np.degrees(np.arctan2(y, x)) + 360) % 360
        # The illuminated ceramic armor is bolted over continuous metallic tracks.
        span = ~(sector(a, 61, 82) | sector(a, 218, 228))
        base = span & (r > 82) & (r < 101)
        dst[base & (abs(d) < 3.8)] = 2
        dst[base & (abs(d) < 4.9) & ((r < 84.4) | (r > 98.0))] = 9
        dst[base & (abs(d) < 5.3) & ((r < 83.3) | (r > 100.0))] = 11
        panels = base & (r > 85.0) & (r < 97.4) & ((a+1.4) % 12 > 1)
        dst[panels & (abs(d) < 5.1)] = 5
        face = panels & (abs(d) > 3.7) & (abs(d) < 5.1)
        dst[face] = 6
        dst[face & (((a+1.4)//12).astype(int) % 8 == 3)] = 13
        dst[face & (r < 86.7)] = 4
        # Recessed photovoltaic facets. The thin strips run across each plate.
        panels &= (r > 88.1) & (r < 95.0) & ((a+1.4) % 12 > 2.6) & ((a+1.4) % 12 < 10.1)
        dst[panels & (abs(d) > 4.2) & (abs(d) < 5.9)] = 15
        dst[panels & (abs(d) > 4.2) & (abs(d) < 5.9) &
            ((a + 0.2) % 2.5 < .48)] = 18
        # External heat exchangers beyond the principal hull.
        outriggers = span & (r > 99.5) & (r < 104.5) & (a % 30 < 7)
        dst[outriggers & (abs(d) < 3.0)] = 3
        dst[outriggers & (abs(d) < 3.6) & (a % 2.3 < .9)] = 5
        dst[span & (r > 80.4) & (r < 82.4) & (abs(d) < 1.4) & (a % 9 < 5)] = 22

    # Four exposed sections of track terminate in mechanical bumpers.
    for angle in (60.0, 82.6, 217.1, 228.7):
        a = np.radians(angle)
        rod(grid, f.polar(83,a,0), f.polar(99,a,0), 3.1, 3)
        rod(grid, f.polar(86,a,2.4), f.polar(97,a,2.4), 1.5, 13)
    # A rear space frame leaves the middle open for the steerable telescope.
    for degrees in (6, 137, 253):
        a = np.radians(degrees)
        anchors = []
        for r in (26, 39, 52, 66, 82):
            spread = 2.4 + (r-26)*.040
            p = f.polar(r, a, -5)
            side = -np.sin(a)*f.x + np.cos(a)*f.y
            anchors.append([p+side*spread, p-side*spread, p-f.n*5])
        for i in range(len(anchors)-1):
            for j in range(3):
                rod(grid, anchors[i][j], anchors[i+1][j], 1.3, 5 if j == 0 else 8)
                rod(grid, anchors[i][j], anchors[i+1][(j+1)%3], .93, 10)
            rod(grid, anchors[i][0], anchors[i][1], 1.1, 3)


def transit(grid, f):
    """Inner ring."""
    for dst, x, y, d in slabs(grid, f, 79, 79, -6.5, 7):
        a = (np.degrees(np.arctan2(y,x)) + 360) % 360
        r = np.hypot(x,y)
        span = ~(sector(a, 22, 38) | sector(a, 160, 186) | sector(a,290,300))
        base = span & (r > 65) & (r < 76)
        dst[base & (abs(d) < 3.8)] = 8
        edge = base & ((r > 73.7) | (r < 66.8))
        dst[edge & (abs(d) < 4.6)] = 10
        panels = base & (r > 67.7) & (r < 73.2) & (a%10 > 1.1) & (abs(d) < 5.1)
        dst[panels] = 10
        dst[panels & (abs(d) > 3.8) & (a%10 > 3)] = 11
        marking = panels & (abs(d) > 3.9) & (r < 70) & (a%10 < 3)
        dst[marking] = 3
        dst[span & (r > 76.2) & (r < 78.1) & (abs(d) < 1.2) & (a%15<12)] = 6
        dst[base & (r > 70.0) & (r < 72.2) & (abs(d)<5.5) & (a%30<2.1)] = 22
    # Azimuth drive pinions.
    for deg in (43, 149, 250):
        a = np.radians(deg)
        rod(grid, f.polar(62.5,a,-2), f.polar(76.5,a,-2), 3.4, 2)
        rod(grid, f.polar(63.5,a,-2), f.polar(65.5,a,-2), 4.2, 13)


def focal_instrument(grid, f):
    """Telescope tube with its service opening."""
    for dst, x, y, d in slabs(grid, f, 34, 34, -36, 30):
        r = np.hypot(x,y)
        a = (np.degrees(np.arctan2(y,x)) + 360) % 360
        # A tapered two-piece tube with a service opening on its lower port side.
        outer = 24.7 + 4*np.clip((d+26)/35,0,1)
        skin = (d > -32) & (d < 21) & (r < outer) & (r > outer-3.8)
        service = sector(a, 202, 269) & (d > -21) & (d < 4)
        skin &= ~service
        dst[skin] = 2
        armor = skin & (r > outer-2.7) & ((a+2)%36>2) & ((d+32)%16.5>2)
        dst[armor] = 6
        dst[armor & ((d < -22) | ((a//36).astype(int)%5 == 0))] = 13
        dst[armor & (d>-21) & (d<-16) & (a%9<5)] = 3
        dst[skin & (r > outer-1.6) & (abs(d+23)<1.1) & (a%7<3.0)] = 24
        # Optical stops reveal increasingly small apertures toward the detector.
        for depth, radius in ((-28,8),(-22,10),(-15,12),(-8,14),(0,17)):
            baffle = (abs(d-depth) < 1.15) & (r < outer-1) & (r > radius)
            dst[baffle] = 1
            dst[baffle & (r<radius+2)] = 9
        detector = (d>-33)&(d<-28)&(r<24.5)
        dst[detector] = 3
        dst[detector & (r < 8.5)] = 23
        # The concave mirror is a tiled surface over a hollow cell. Its spiraled
        # facet pattern follows the pupil rather than being a decal on a solid disk.
        sag = 7.8 + 11.6*(r/25.4)**2
        mirror = (r < 25.7) & (d < sag) & (d > sag-2.8)
        mirror_angle = (a + r*.68) % 360
        ring = np.floor(r/5.1).astype(int)
        spec = np.cos(np.radians(mirror_angle-117))+ .34*np.sin(r*.28)
        dst[mirror] = 15
        dst[mirror & (spec > -.68)] = 16
        dst[mirror & (spec > -.15)] = 17
        dst[mirror & (spec > .61)] = 18
        dst[mirror & (spec > 1.02)] = 19
        border = (r%5.1 < .8) | (((mirror_angle + (ring%2)*13) % 32 < 2.3) & (r>8.5))
        dst[mirror & border] = 14
        rim = (r>25.4) & (r<30.0) & (d>17.8) & (d<23.2)
        dst[rim] = 9
        dst[rim & (d>21) & (a%30>2)] = 11
        dst[(r>29.5) & (r<31.6) & (d>16.6) & (d<22) & (a%45<14)] = 3
        dst[(r>26.9) & (r<28.9) & (d>22) & (d<23.7) & (a%30<5.4)] = 22
        # Copper secondary mirror and its three spider vanes.
        disk = (r < 5.4) & (abs(d-23.8) < 1.8)
        dst[disk] = 9
        dst[disk & (r < 3.4) & (d > 23)] = 23
    for degree in (42, 162, 282):
        a = np.radians(degree)
        rod(grid, f.polar(4.2,a,23.2), f.polar(26.3,a,20.8), .98, 3)


def solar_wing(grid, f, hx, hy):
    """One solar panel."""
    for dst, x, y, d in slabs(grid, f, hx+1, hy+1, -3, 3):
        ax, ay = abs(x), abs(y)
        shape = (ax < hx) & (ay < hy) & (ax+ay<hx+hy-2.6)
        dst[shape & (abs(d)<1.45)] = 10
        cells = shape & (ax < hx-1.55) & (ay < hy-1.55) & (abs(d)<1.9)
        dst[cells] = 14
        u,v = (x+hx-1.5), (y+hy-1.5)
        tiles = cells & (u%5.2>0.85) & (v%5.1>0.95)
        dst[tiles] = 15
        dst[tiles & ((u//5.2 + v//5.1)%3==1)] = 16
        dst[tiles & (v%5.1>4.5)] = 17


def feed_dish(grid, f):
    """Parabolic dish antenna."""
    for dst,x,y,d in slabs(grid, f, 15, 15, -3, 11):
        r = np.hypot(x,y)
        a = (np.degrees(np.arctan2(y,x)) + 360) % 360
        sag = .031*r*r
        shell = (r<14.8) & (d<sag) & (d>sag-2)
        dst[shell] = 6
        dst[shell & (a%30 < (21/(r+1))) & (r>4)] = 4
        dst[shell & (r>13)] = 10
        dst[shell & (r<4)] = 2
    for degree in (0,120,240):
        a = np.radians(degree)
        rod(grid,f.polar(13,a,5), f.point(0,0,10), .78, 3)
    rod(grid,f.point(0,0,9), f.point(0,0,11.3), 1.5, 22)


def service_dock(grid, primary):
    """Pressurized modules on their support frame."""
    # A two-bay pressure vessel sits outside the gimbal sweep on an A-frame.
    # Each module is a closed pressure shell. The separated end bulkheads and
    # connecting tube are visible when the dock is cut longitudinally.
    port = CENTER + RIGHT*79 - UP*51 + FRONT*37
    axis = unit(RIGHT*.91 + FRONT*.38 + UP*.13)
    f = Frame(port, axis, UP)
    for deg, tip in ((297,-15),(324,4)):
        p = primary.polar(94,np.radians(deg),-3)
        dest = f.point(5,-1,tip)
        rod(grid,p,dest,1.8,3)
        rod(grid,p+RIGHT*4,dest+RIGHT*3,1.05,10)
        for t in (0.25,0.5,0.75):
            q = p*(1-t)+dest*t
            rod(grid,q,q+(dest-p)*.15+RIGHT*3,1.0,5)
    for dst,x,y,d in slabs(grid,f,9,10,-22,23):
        ax,ay = abs(x),abs(y)
        hull = (ax<6.4)&(ay<8.5)&(ax+ay<12.2)
        interior = (ax<4.6)&(ay<6.6)&(ax+ay<9.3)
        shell = hull & ~interior
        for a,b in ((-19,-4),(0,18)):
            body = hull & (d>a) & (d<b) & (shell | (d<a+2.25) | (d>b-2.25))
            dst[body] = 6
            dst[body & ((d<a+2.25)|(d>b-2.25))] = 4
            line = body & (ax<2.5) & (ay>6.2) & (d>a+2.5)&(d<b-2.5)
            dst[line] = 2
            dst[line & ((d-a)%4.8>2.2)&(x>-.5)] = 24
            dst[body & (x>4.5) & (abs(d-(a+b)/2)<1.9)] = 13
        vestibule = (np.hypot(x,y)<4.5)&(d>-4.5)&(d<.5)
        dst[vestibule] = 8
        flange = (np.hypot(x,y)<5.5)&(d>17)&(d<21)
        dst[flange] = 2
        dst[flange & (np.hypot(x,y)>4.1)] = 10
    # Outboard aerials and a shaded foredeck with two levels of safety rail.
    for depth in (-17,0,15):
        rod(grid, f.point(5,3,depth),f.point(11,3,depth),.86,5)
    rod(grid,f.point(10.5,3,-17),f.point(10.5,3,15),.9,10)
    rod(grid,f.point(6,-1,-14),f.point(17,-1,-14),1.0,3)
    rod(grid,f.point(16.5,-1,-14),f.point(18,-1,-14),1.1,23)


def build():
    """Assemble all parts into one grid."""
    grid = np.zeros((SIZE,SIZE,SIZE), dtype=np.uint8)
    primary = Frame(CENTER, FRONT*.56 - RIGHT*.36 + UP*.75)
    secondary = Frame(CENTER, FRONT*.57 + RIGHT*.81 + UP*.08)
    barrel = Frame(CENTER, FRONT*.84 + RIGHT*.39 + UP*.33)
    collector(grid, primary)
    transit(grid, secondary)
    focal_instrument(grid, barrel)

    # Remote power bus trails below the array on an open three-chord boom.
    bus = CENTER - RIGHT*92 - UP*55 - FRONT*9
    start = primary.polar(90,np.radians(198),0)
    for shift in (-2.2,2.2):
        rod(grid,start+UP*shift,bus+UP*shift,1.25,4)
    for t0 in np.linspace(0,1,7)[:-1]:
        t1 = t0+1/6
        rod(grid,(1-t0)*start+t0*bus-UP*2.2,(1-t1)*start+t1*bus+UP*2.2,.9,10)
    rod(grid,bus-UP*4,bus+UP*5,4.6,5)
    rod(grid,bus-UP*2,bus+UP*1.3,5.3,12)
    wing_n = unit(FRONT*.8+RIGHT*.18+UP*.57)
    wing_x = unit(RIGHT*.76+UP*.65)
    left = Frame(bus,wing_n,wing_x)
    for s in (-1,1):
        p = bus + left.x*s*20
        rod(grid,bus,p,1.4,11)
        solar_wing(grid,Frame(p,wing_n,wing_x),13.7,6.4)
    # A second, asymmetric antenna perch balances the power bus.
    dish_base = CENTER+RIGHT*103 + UP*53 - FRONT*2
    source = primary.polar(92,np.radians(25),-1)
    rod(grid,source,dish_base,1.65,5)
    rod(grid,source-UP*4,dish_base-UP*2,1.25,8)
    rod(grid,dish_base-UP*5,dish_base+UP*2,3.8,13)
    feed_dish(grid,Frame(dish_base+UP*5,FRONT*.62+RIGHT*.24+UP*.78))

    service_dock(grid, primary)

    # Observatory counterweight and small habitat with two rows of cabin ports.
    tail = Frame(barrel.point(0,0,-38),barrel.n,barrel.x)
    for dst,x,y,d in slabs(grid,tail,16,13,-13,7):
        hull = (abs(x)<15.8)&(abs(y)<12.2)&(abs(x)+abs(y)<23)&(d>-12)&(d<7)
        dst[hull] = 6
        dst[hull & (abs(d+5)<1.4)] = 8
        dst[hull & (d<-8)] = 3
        windows = hull & (abs(d+1)<1.2) & (x%5<2.6) & (abs(y)>10.4)
        dst[windows] = 24
    return grid


if __name__ == '__main__':
    write_scene("heliostat", build(), PALETTE)
