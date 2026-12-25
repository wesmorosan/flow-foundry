"""Generate The Drowned Archive, a cutaway river cavern, in VOX z-up space."""
import math

import numpy as np

from common import write_scene


# Cold bedrock and green copper frame the warmer limestone and amber reading rooms.
PALETTE = {
    1: (42, 45, 59), 2: (57, 57, 75), 3: (74, 72, 87),
    4: (87, 84, 99), 5: (105, 101, 109), 6: (124, 112, 115),
    7: (116, 87, 95), 8: (166, 120, 115), 9: (72, 94, 96),
    10: (83, 115, 109), 11: (109, 141, 124),
    12: (17, 74, 81), 13: (26, 108, 108), 14: (40, 141, 134),
    15: (72, 167, 146), 16: (122, 193, 168),
    17: (178, 143, 111), 18: (211, 176, 130), 19: (224, 192, 152),
    20: (153, 113, 90), 21: (103, 76, 69), 22: (74, 61, 59),
    23: (47, 86, 85), 24: (75, 120, 106), 25: (157, 89, 64),
    26: (192, 116, 80), 27: (194, 147, 80), 28: (110, 75, 56),
    29: (255, 195, 106), 30: (255, 154, 77), 31: (103, 248, 213),
    32: (177, 251, 219), 33: (89, 52, 48), 34: (126, 67, 55),
    35: (83, 105, 109), 36: (206, 166, 109), 37: (47, 41, 54),
    38: (106, 151, 139), 39: (54, 133, 129), 40: (118, 206, 171),
}
NX, NY, NZ = 232, 188, 154


def generate():
    """Build the complete scene as a uint8 grid in [z, y, x] order."""
    rng = np.random.default_rng(4139)
    grid = np.zeros((NZ, NY, NX), np.uint8)
    y, x = np.indices((NY, NX))
    sin, cos = np.sin, np.cos

    def box(x0, x1, y0, y1, z0, z1, material):
        """Half-open intervals clipped to the grid."""
        grid[max(0,z0):min(NZ,z1), max(0,y0):min(NY,y1), max(0,x0):min(NX,x1)] = material

    def blockwork(x0, x1, y0, y1, z0, z1):
        for z in range(z0, z1, 3):
            offset = 4 * ((z // 3) % 2)
            for bx in range(x0 - offset, x1, 8):
                box(max(x0,bx), min(bx+8,x1), y0, y1, z, min(z+3,z1),
                    rng.choice([17, 17, 17, 18, 19, 20], p=[.27,.20,.19,.20,.10,.04]))

    def river_axis(yy):
        return 121 + 15*sin((yy+4)*.044) - .10*(yy-72) + 5*sin(yy*.091)

    # Wandering stepped travertine pools. Each tread has a winding downstream lip.
    section = y + 3.4*sin(x*.085 + y*.016) + 1.8*cos(.17*x)
    water = 10 + 3*(section>21) + 4*(section>46) + 6*(section>75)
    water += 5*(section>108) + 5*(section>144) + 6*(section>161)
    dist = np.abs(x - river_axis(y))
    width = 17 + 3*sin(y*.09) + 4*cos(y*.027) + .038*(NY-y)
    ripple = 2*sin(.11*x+.05*y) + 1.8*cos(.13*y-.09*x)
    bank = np.maximum(0, dist-width+ripple)
    rough = sin(.12*x+.031*y) + 1.3*sin(.10*y-.036*x) + .45*cos(.28*x-.065*y)
    height = water - 4 + np.minimum(bank*.60, 25) + rough * np.clip(bank/8,0,1)*2.1
    # Foreground banks remain low enough to see through the bridge from below.
    height += 8*np.exp(-((x-42)/35)**2-((y-86)/39)**2)
    height += 6*np.exp(-((x-207)/25)**2-((y-87)/30)**2)
    height = np.maximum(4, np.floor(height/2)*2)
    edges = ((np.abs((x-115)/115)**4.4 + np.abs((y-96)/92)**4.4)
             + .068*sin(.08*x+.043*y) + .045*sin(.10*y-.047*x))
    footprint = edges < 1

    # An irregular backing cliff and a broken natural arch carry hanging formations.
    rear = 162 + 7*cos(.063*x) + 3*sin(.14*x)
    ridge_top = 92 + 20*sin(x*.046+1.6) + 8*cos(x*.112) + 5*sin(y*.13+x*.042)
    ridge_top += 23*np.exp(-((x-186)/40)**2)
    roof_under = 96 + 9*cos(x*.062+.9) + 3*sin(.13*y)
    roof_front = rear-10-25*np.exp(-((x-177)/45)**2)-11*np.exp(-((x-20)/15)**2)
    spikes = np.full((NY,NX), 1e4)
    for _ in range(84):
        cx = rng.uniform(3,NX-6)
        cy = rng.uniform(roof_front[0,int(cx)] + 2, rear[0,int(cx)]+2)
        r = rng.uniform(1.7,6)
        extent = rng.uniform(6,27)
        if cx > 145 and _ % 2 == 0:
            extent *= 1.4
        d = np.sqrt(((x-cx)/r)**2+((y-cy)/(.94*r))**2)
        spikes = np.minimum(spikes, roof_under-extent*np.maximum(0,1-d)**1.25)
    ripple_dist = np.abs((.45*sin(.19*y+.045*x) + .24*cos(.29*x-.07*y)))
    for z in range(NZ):
        base = (z < height) & footprint
        rock = (y >= rear-.055*(z-60) + 2.8*sin(z*.13+x*.08)) & (z <= ridge_top)
        cornice = (y > roof_front+1.6*cos(z*.16+x*.06)) & (z >= np.minimum(roof_under,spikes)) & (z <= ridge_top)
        occupied = (base|rock|cornice) & footprint
        strata = z + 2.5*sin(.07*x+.025*y)+3.6*sin(.045*y-.049*x)+sin(x*.14+.06*y)
        rock_id = np.select([(strata%27)<1.5,(strata%27)<3.1,(strata%16)<3,
                             (strata%16)<6,(strata%16)<12],
                            [8,7,2,4,3],default=5)
        # Exposed, wetted limestone has a mossy layer. Banded copper intrusions persist inside.
        floor_skin = base & (z>=height-2)
        rock_id = np.where(floor_skin & (bank<14), np.where(rough>0,10,9),rock_id)
        rock_id = np.where(floor_skin & (bank>=14) & (rough>1.3),6,rock_id)
        grid[z,occupied] = rock_id[occupied]
        is_water = footprint & (dist<width+9) & (z>height-.25) & (z<=water)
        tone = np.where(dist<width*.70,12,13)
        tone = np.where((dist>width*.79) & (ripple_dist>.23),14,tone)
        # Broken, curved, fine lines rather than uniformly noisy water.
        current = sin(x*.26+y*.094+2.2*sin(y*.125)) + .66*cos(x*.12-.17*y)
        tone = np.where((current>1.32)&(z==water),15,tone)
        for lip in [21,46,75,108,144,161]:
            above = section-lip
            foam = (above>=.15)&(above<1.6)&(dist<width) & (z==water)
            tone = np.where(foam, np.where(current>.7,32,16),tone)
            cascade = (above>=0)&(above<2.1)&(dist<=width)&(z<water)
            tone = np.where(cascade,np.where((x+np.floor(.5*sin(y)))%6<2,16,14),tone)
        grid[z,is_water] = tone[is_water]

    # A natural bridge at the back is bored all the way through the deposit.
    # Its irregular rim exposes a lip of stalactites against an open silhouette.
    for z in range(54,108):
        bore = ((x-183-3*sin(y*.085))/28)**2 + ((z-76)/24)**2
        throat = (bore < 1+.08*sin(.19*x+.12*y)) & (y>145)
        ceiling = (z > 87) & (z>=spikes-8)
        grid[z, throat & ~ceiling] = 0

    # Buried cisterns and maintenance drifts appear when the volume is sliced.
    for cx,cy,cz,rx,ry,rz in [(43,79,22,18,22,10),(58,110,29,25,12,10),
                               (173,83,24,17,14,9),(187,114,32,15,24,10)]:
        zz,yy,xx = np.ogrid[-rz:rz+1,-ry:ry+1,-rx:rx+1]
        chamber=(xx/rx)**2+(yy/ry)**2+(zz/rz)**2<1
        g=grid[cz-rz:cz+rz+1,cy-ry:cy+ry+1,cx-rx:cx+rx+1]
        g[chamber] = 0
        box(cx-rx//2,cx+rx//2+1,cy-3,cy+4,cz-rz+2,cz-rz+3,18)
        for bx in range(cx-rx//2,cx+rx//2,6):
            box(bx,bx+1,cy-4,cy-3,cz-rz+3,cz-1,27)
            box(bx,bx+1,cy-4,cy-3,cz-1,cz+1,29)

    def cut_arch(cx, y0, y1, bottom, spring, radius, mark=True):
        """Carve a semicircular opening and optionally lay its radial stone voussoirs."""
        for dx in range(-radius-2,radius+3):
            xx = cx+dx
            if abs(dx)<=radius:
                top = spring+int(math.sqrt(radius**2-dx**2))
                box(xx,xx+1,y0,y1,bottom,top+1,0)
                if mark:
                    hi = spring+int(math.sqrt((radius+2)**2-dx**2))
                    box(xx,xx+1,y0,y0+1,top+1,hi+1,19 if (abs(dx)//3)%2 else 18)
            elif mark:
                top = spring+int(math.sqrt((radius+2)**2-dx**2))
                box(xx,xx+1,y0,y0+1,spring,top+1,19)

    # Five independently bored arches carry a slender crossing above the pools.
    blockwork(39,194,81,91,16,59)
    for cx,r in [(55,10),(84,13),(117,16),(151,13),(178,9)]:
        cut_arch(cx,81,91,15,34,r)
    for cx in [41,68,99,134,165,191]:
        for zz,r in [(24,4),(27,3),(30,2)]:
            box(cx-r,cx+r+1,78,94,zz,zz+3,20)
        blockwork(cx-2,cx+3,79,93,33,56)
        box(cx-3,cx+4,78,94,55,57,19)
    for zz,dep,c in [(57,1,20),(58,2,19),(59,1,18),(60,0,21)]:
        box(37,196,81-dep,91+dep,zz,zz+1,c)
    for side in [80,91]:
        box(37,197,side,side+1,62,63,18)
        for bx in range(38,198,5):
            box(bx,bx+1,side,side+1,60,63,18)
    for bx in (44,69,99,134,165,192):
        box(bx-1,bx+2,79,82,60,64,18)
        box(bx,bx+1,80,81,64,67,22)
        box(bx-1,bx+2,79,82,67,69,29)
        box(bx-1,bx+2,79,82,69,70,23)

    def hall(x0, x1, y0, y1, floor, ceiling, openings):
        # A vaulted reading gallery with glazed clerestory, books and tables.
        blockwork(x0,x1,y0,y1,floor,ceiling)
        box(x0+3,x1-3,y0+3,y1-3,floor+2,ceiling-3,0)
        box(x0+1,x1-1,y0+1,y1-1,ceiling-2,ceiling,20)
        for cx in openings:
            cut_arch(cx,y0,y0+3,floor+3,ceiling-10,4)
        for sy in range(y0+7,y1-4,7):
            box(x0+4,x1-4,sy,sy+2,floor+2,floor+3,28)
            for zz in range(floor+4,ceiling-5,4):
                box(x0+4,x1-4,sy,sy+2,zz,zz+1,28)
                for sx in range(x0+5,x1-5,2):
                    if rng.random()<.78:
                        box(sx,sx+int(rng.integers(1,3)),sy,sy+1,zz+1,
                            zz+int(rng.integers(2,5)),rng.choice([25,34,36,23,17,21]))
                for sx in [x0+4,x1-5]:
                    box(sx,sx+1,sy,sy+2,zz,zz+4,28)
        for i,cx in enumerate(openings):
            # Leave half the portal open to retain a visible path into the room.
            box(cx-2,cx+2,y0+4,y0+5,floor+4,ceiling-8,29 if i%2==0 else 30)
            box(cx,cx+1,y0+3,y0+4,floor+3,ceiling-8,21)
            box(cx-3,cx+3,y0+3,y0+4,ceiling-12,ceiling-11,21)

    def cornice(x0,x1,y0,y1,z):
        box(x0-1,x1+1,y0-1,y1+1,z,z+2,19)
        box(x0-2,x1+2,y0-2,y1+2,z+2,z+3,20)
        box(x0-1,x1+1,y0-1,y1+1,z+3,z+4,18)

    # A timber undershot wheel: twin iron-shod rims, radial spokes, staggered paddles.
    wx,wy,wz,wr = 155,74,34,13
    for dy in (0,5):
        for dz in range(-wr-1,wr+2):
            for dx in range(-wr-1,wr+2):
                r=math.hypot(dx,dz)
                angle=math.atan2(dz,dx)
                if wr-2.0<r<=wr+.1 or (r<wr-1 and abs(math.sin(angle*5))<1.6/max(1,r)):
                    box(wx+dx,wx+dx+1,wy+dy,wy+dy+1,wz+dz,wz+dz+1,27 if r>wr-1 else 28)
    for k in range(20):
        ang=2*math.pi*k/20
        bx=wx+round((wr+.2)*math.cos(ang))
        bz=wz+round((wr+.2)*math.sin(ang))
        box(bx-1,bx+1,wy-1,wy+7,bz,bz+2,25 if k%3 else 26)
    box(wx-2,wx+3,wy-2,86,wz-2,wz+3,21)
    box(wx-1,wx+2,wy-3,wy-2,wz-1,wz+2,27)
    # Fragments of a mossy intake channel lead out of the gorge wall.
    box(wx+13,wx+29,wy,wy+5,wz+7,wz+8,28)
    box(wx+13,wx+29,wy,wy+1,wz+8,wz+9,26)
    box(wx+13,wx+29,wy+4,wy+5,wz+8,wz+9,26)

    # The left tower houses two distinct library levels below an observatory dome.
    x0,x1,y0,y1 = 36,77,91,129
    blockwork(x0,x1,y0,y1,36,59)
    hall(x0,x1,y0,y1,59,80,[44,56,68])
    cornice(x0,x1,y0,y1,80)
    hall(x0+2,x1-2,y0+2,y1-2,84,103,[45,56,67])
    cornice(x0+2,x1-2,y0+2,y1-2,103)
    for bx in [37,73]:
        for by in [92,124]:
            blockwork(bx,bx+3,by,by+3,59,104)
            box(bx-1,bx+4,by-1,by+4,102,105,19)
    # Rib lines follow meridians over a hollow oval copper shell.
    u,v=x-56,y-110
    angle=np.arctan2(v/16,u/19)
    radial=np.sqrt((u/19)**2+(v/16)**2)
    for z in range(107,128):
        r=math.sqrt(max(0,1-((z-107)/20)**2))
        skin = (radial<=r+.075) & (radial>=r-.085)
        ribs = np.abs(np.sin(angle*8))<.15+max(0,(z-118)/60)
        grid[z,skin] = np.where(ribs,27,np.where(np.floor(angle*8/math.pi)%3==0,24,23))[skin]
    box(53,60,107,114,126,129,27)
    box(55,58,109,112,129,137,23)
    box(56,57,110,111,137,141,27)
    # Copper awnings and a descending colonnaded west annex.
    hall(6,38,100,124,56,76,[13,23,33])
    cornice(6,38,100,124,76)
    for k in range(12):
        box(5,38,100+k,125-k,80+k,81+k,24 if k%4 else 23)

    blockwork(7,38,101,123,30,56)
    for cx in [14,29]:
        cut_arch(cx,101,123,29,44,5)
    # The upper and lower east facades open directly into the stacks.
    for wall,base,limit in [(76,59,80),(74,84,103)]:
        for wy in (100,110,120):
            for dy in range(-3,4):
                zz = limit-9 + int(math.sqrt(9-dy*dy))
                box(wall-3,wall+1,wy+dy,wy+dy+1,base+5,zz+1,0)
                box(wall-4,wall-3,wy+dy,wy+dy+1,base+6,zz,29 if dy else 21)
            box(wall,wall+2,wy-3,wy+4,base+4,base+5,19)
        for sy in range(95,125,9):
            box(wall,wall+2,sy,sy+2,base+1,limit,20)

    # Opposite bridgehead, narrow belfry and water-level gauge.
    blockwork(181,202,79,105,38,62)
    cut_arch(191,79,105,39,47,5)
    hall(183,200,81,103,63,81,[191])
    cornice(183,200,81,103,81)
    for bx in [185,196]:
        for by in [84,98]:
            box(bx,bx+2,by,by+2,85,96,18)
    for k in range(9):
        box(181+k,202-k,80+k,104-k,96+k,97+k,23 if k%3 else 24)
    box(190,193,90,94,102,107,27)
    for j in range(23):
        box(194+j//3,201+j//3,79-j,80-j,28,61-j,18 if j%3 else 17)
    # A clocklike circular gauge with bronze frame inset in the facing wall.
    for dz in range(-6,7):
        for dx in range(-6,7):
            r=math.hypot(dx,dz)
            if r<=6:
                m=27 if r>4.7 else 23
                if (dx==0 and dz>=0) or (dz==-dx and dx>0):
                    m=29
                box(191+dx,192+dx,79,80,72+dz,73+dz,m)

    # Catwalk and stone steps connect the reading galleries to the bridge.
    box(15,86,86,94,58,61,17)
    for sx in range(18,34):
        box(sx,sx+1,77,88,45,46+(sx-18),18)
    for cx in [80,85,90]:
        box(cx,cx+1,94,133,61,62,28)
    for sy in range(94,134,3):
        box(79,92,sy,sy+2,62,63,26)
    for sy in [95,108,122,132]:
        box(79,80,sy,sy+1,59,68,28)
        box(91,92,sy,sy+1,59,68,28)
    box(79,80,94,134,67,68,28)
    box(91,92,94,134,67,68,28)

    def crystal(cx,cy,h,r,lean_x,lean_y):
        if not (0<=cx<NX and 0<=cy<NY and footprint[cy,cx]):
            return
        base=int(height[cy,cx])-2
        for i in range(h):
            rad=r*min(1,(h-i)/(h*.34))
            sx=cx+lean_x*i/h
            sy=cy+lean_y*i/h
            for by in range(max(0,int(sy-r-1)),min(NY,int(sy+r+2))):
                for bx in range(max(0,int(sx-r-1)),min(NX,int(sx+r+2))):
                    dx,dy=bx-sx,by-sy
                    if max(abs(dx),.5*abs(dx)+.866*abs(dy)) <= rad:
                        grid[base+i,by,bx] = (31 if i>h*.87 else
                            40 if dx>.2*rad else 38 if dy<-.25*rad else 39)
    for cx,cy,size in [(181,41,20),(91,18,11),(94,113,11),(153,142,18),
                       (37,52,10),(206,117,15),(60,140,21),(149,63,8)]:
        for i in range(6):
            dx,dy=rng.integers(-7,8,2)
            h=int(rng.uniform(.28,1)*size) if i else size
            crystal(cx+dx,cy+dy,h,max(1.4,h*.19),dx*.55,dy*.5)

    # A tethered skiff and its warm cabin lamp establish scale in the lowest basin.
    cy=36
    cx=int(river_axis(cy))
    bz=int(water[cy,cx])+1
    for i,w in enumerate([0,1,2,2,2,2,2,1,0]):
        box(cx-w,cx+w+1,cy+i,cy+i+1,bz,bz+1,28)
        for lx in {cx-w,cx+w}:
            box(lx,lx+1,cy+i,cy+i+1,bz+1,bz+2,26)
    box(cx-2,cx+3,cy+4,cy+5,bz+1,bz+2,17)
    box(cx,cx+1,cy+2,cy+3,bz+1,bz+4,22)
    box(cx,cx+1,cy+2,cy+3,bz+4,bz+5,29)
    return grid


if __name__ == '__main__':
    write_scene('abyss', generate(), PALETTE)
