"""Generate Fault Kiln. Coordinates are in cells, with z up and south at y=0."""
import numpy as np
from common import write_scene

W, D, H = 224, 192, 160
# 1–14 geology, 15–29 construction, 30–36 heat and instrumentation.
PALETTE = {
    1:(47,48,59), 2:(59,59,71), 3:(74,71,79), 4:(90,77,80),
    5:(108,75,73), 6:(138,85,69), 7:(170,111,78), 8:(102,86,89),
    9:(125,113,114), 10:(83,88,97), 11:(64,70,80), 12:(102,104,111),
    13:(164,136,107), 14:(55,49,59),
    15:(46,56,66), 16:(76,89,99), 17:(119,133,141), 18:(165,166,158),
    19:(197,192,166), 20:(222,163,62), 21:(239,189,86), 22:(156,87,46),
    23:(123,65,56), 24:(174,86,55), 25:(65,99,104), 26:(99,153,149),
    27:(207,203,178), 28:(45,62,69), 29:(81,67,62),
    30:(127,41,40), 31:(205,50,31), 32:(252,87,32), 33:(255,164,49),
    34:(255,225,129), 35:(255,210,115), 36:(130,234,217)
}


def build():
    """Build the complete scene as a uint8 grid in [z, y, x] order."""
    rng = np.random.default_rng(69265)
    a = np.zeros((H,D,W), np.uint8)
    y,x = np.mgrid[:D,:W]
    # The front of the specimen and its right side are clean geological sections.
    dx,dy = (x - 111) / 85, (y - 91) / 64
    radius = np.sqrt((dx + .07*dy)**2 + (dy - .10*dx)**2)
    wrinkle = .035*np.sin(x*.115+y*.046) + .022*np.cos(y*.14-x*.083)
    rim = radius + wrinkle
    footprint = ((x >= 9) & (x <= 215) & (y >= 12) & (y <= 180) &
                 (x+y > 37) & (x+y < 377) & (x-y < 193) & (y-x < 146))
    ridge = (5 + 15*(y/D) + 10*np.exp(-((x-46)/47)**2) +
             8*np.maximum(0,dy) + 4*np.sin(y*.055+x*.022))
    levels = np.clip(np.floor((rim-.32)*8), 0, 7)
    top = 24 + levels*(ridge/7 + 1.4)
    top += np.floor((4*np.sin(.043*x+.060*y)+3*np.sin(.049*x-.085*y))/3)*2
    top += np.floor(10*np.maximum(0,-dx-.3)*np.maximum(0,.35+dy))
    # Preserve the sweeping open lava apron. A lower lip reveals the river outlet.
    river_x = 112 + .17*(y-62) + 14*np.sin(y*.055+.2)
    river_width = 4+2*np.sin(.040*y)+16*np.exp(-((y-86)/22)**2)
    channel = (np.abs(x-river_x)<river_width) & (y<99)
    top = np.where(channel,np.minimum(top,22+np.floor(y/48)),top)
    top = np.maximum(14,np.floor(top)).astype(int)
    # A slipped fault displaces *every* sediment layer. Veins follow separate
    # analytic sheets, so any section position has its own recognizable geology.
    warp = (3.4*np.sin(.040*x+.009*y) + 2.7*np.sin(.052*y-.023*x)
            + 3*np.tanh((x-.27*y-70)/4) + .045*y)
    material_sequence = np.array([3,3,4,5,5,6,6,7,6,5,4,3,3,2,2,1,1,2,8,8,9,8,3,3,4,5,6,7,13,7,5,4,3,2,1,1,1],np.uint8)
    for z in range(int(top.max())+1):
        layer = np.floor(z-warp).astype(int) % len(material_sequence)
        geology = material_sequence[layer].copy()
        main_vein = (np.abs(x-(93+.32*y+.70*z+8*np.sin(.115*z+y*.025))) /
                     (1.3+2.4*np.exp(-((z-12)/9)**2)))
        branch = np.abs(z-(9 + .036*y + .13*x+5*np.sin(x*.048+y*.023)))/(1.25+.75*np.cos(y*.042))
        heat = np.minimum(main_vein,branch)
        geology[heat < 1.50] = 30
        geology[heat < .90] = 31
        geology[heat < .53] = 32
        geology[(heat < .19) & (main_vein < .7)] = 33
        mask = footprint & (z <= top)
        a[z,mask] = geology[mask]

    def box(lo, hi, mat):
        x0,y0,z0 = np.maximum(np.floor(lo).astype(int),0)
        x1,y1,z1 = np.minimum(np.ceil(hi).astype(int),[W-1,D-1,H-1])
        if x1>=x0 and y1>=y0 and z1>=z0:
            a[z0:z1+1,y0:y1+1,x0:x1+1] = mat

    def bar(start,end,r,mat):
        p,q = np.array(start),np.array(end)
        for t in np.linspace(0,1,int(np.max(abs(q-p))*1.6)+2):
            c = np.rint(p+(q-p)*t).astype(int)
            box(c-r,c+r,mat)

    def disc(cx,cy,z0,z1,r,m,inner=0):
        v,u=np.ogrid[max(0,cy-r):min(D,cy+r+1),max(0,cx-r):min(W,cx+r+1)]
        rr=(u-cx)**2+(v-cy)**2
        a[max(z0,0):min(H,z1+1),max(0,cy-r):min(D,cy+r+1),max(0,cx-r):min(W,cx+r+1)][:,(rr<=r*r)&(rr>=inner**2)] = m

    # Massive five- to six-sided basalt joints. Variable heads catch grazing light.
    for j in range(25):
        for i in range(25):
            cx,cy=6+i*9+(j%2)*4,4+j*8
            if cx>=W-6 or cy>=D-6 or not footprint[cy,cx]:
                continue
            r = rim[cy,cx]
            west=(cx<106 and cy<146 and cx>19 and cy>26)
            east=(cx>127 and cy>45 and cx<201 and cy<146)
            if not (.67<r<1.10 and (west or east)) or rng.random()<.16:
                continue
            h=int(top[cy,cx]+rng.integers(2,11)+(8 if west else 2))
            tint=int(rng.choice([1,2,3,10,11,11]))
            for off in range(-4,5):
                half=4 if abs(off)<3 else (3 if abs(off)==3 else 2)
                box((cx-half,cy+off,max(0,top[cy,cx]-13)),(cx+half,cy+off,h),tint)
                if (i+j)%3:
                    box((cx-half,cy+off,h),(cx+half,cy+off,h),10 if tint!=3 else 12)

    # A viscous magma lake with rifts between darker plates and thin incandescent wakes.
    lake = (rim < .48) | channel
    flow = np.sin(.11*x+.13*y+1.6*np.sin(.11*y))+.64*np.cos(.17*x-.10*y) + .32*np.sin(.31*y+.16*x)
    lava = np.full((D,W),32,np.uint8)
    lava[flow>.32]=31
    lava[flow>1.0]=30
    lava[flow>1.42]=14
    lava[flow<-.33]=33
    lava[flow<-.92]=34
    lake &= footprint
    ar,ac=np.nonzero(lake)
    for off in (-1,0):
        a[np.minimum(top[ar,ac],24)+off,ar,ac]=lava[ar,ac]
    # Carve away banks that intrude above the lava plane.
    for z in range(25, int(top.max())+1):
        a[z,lake] = 0
    # The river discharges down the cut face. Filaments flicker within the dark skin.
    for zz in range(3,24):
        row=12; cord=(np.abs(np.arange(W)-river_x[row]-np.sin(zz*.25))<river_width[row]*.65)
        a[zz,row,cord] = np.where(np.sin(np.arange(W)[cord]*1.3+.10*zz)>.25,33,31)

    # Foundry campus excavated into the rear wall, with a large furnace mouth.
    foundation=65
    box((36,128,32),(139,164,foundation-2),3)
    box((34,126,foundation-2),(141,167,foundation),17)
    box((38,131,foundation+1),(108,162,94),16)
    box((39,130,68),(107,130,72),15)
    for xx in range(40,109,8):
        box((xx,129,67),(xx+1,130,94),18)
        if xx+6 <109:
            box((xx+2,129,83),(xx+6,130,87),28)
            box((xx+2,129,85),(xx+5,129,86),26)
    for xx in range(39,108,14):
        # Industrial sawtooth skylights with a glazed clerestory facing the pit.
        for dd in range(12):
            ht=95+(11-dd)//2
            box((xx+dd,133,94),(xx+dd,161,ht),17 if dd%3 else 18)
        box((xx,131,95),(xx+2,161,100),25)
        box((xx,131,98),(xx+1,160,99),26)
    box((49,126,66),(67,130,82),15)
    for xx in range(51,67,3):
        box((xx,126,66),(xx+1,126,79),32 if xx%2 else 31)
    box((48,126,80),(68,127,82),22)
    # Pair of tapered stacks, service hoops, last stage capped with a black liner.
    for cx,cy,bottom,h,r in [(48,145,96,145,5),(67,153,96,133,4)]:
        for zz in range(bottom,h):
            rad= r + (zz < bottom+6) - (zz>h-15)
            col=23 if zz<h-25 else (19 if (zz//5)%2 else 24)
            disc(cx,cy,zz,zz,rad,col)
        for zz in range(bottom+9,h-7,13):
            disc(cx,cy,zz,zz, r+1,16, r)
        disc(cx,cy,h,h,r,16)
        disc(cx,cy,h,h,r-2,14)
    # Boxy boiler tower and two pressure vessels with pipes emerging from hatches.
    box((110,139,65),(136,161,91),15)
    for cx in (115,131):
        disc(cx,150,84,108,7,19)
        for zz in (85,95,105):
            disc(cx,150,zz,zz,7,17,6)
        disc(cx,150,109,110,6,18)
        disc(cx,150,111,111,4,17)
        disc(cx,150,112,113,1,36)
    # Parallel trunk pipes lead across the bank and down a maintenance rack.
    for cy in (119,124):
        bar((53,cy,71),(143,cy,71),1,24)
        bar((143,cy,71),(154,cy,60),1,24)
        for xx in range(56,143,10):
            box((xx,cy-2,69),(xx,cy+2,73),17)
        for xx in range(55,145,18):
            box((xx,cy,51),(xx+1,cy+1,69),15)

    # Travelling gantry. Its open triangular web is modelled on all four sides.
    y0,y1,z0,z1=65,76,99,109
    for px in (37,173):
        for py in (y0,y1):
            box((px-7,py-4,38),(px+7,py+4,53),17)
            for s in (-1,1):
                bar((px+s*6,py,53),(px+s*2,py,z0),1,20)
            for zh in (62,73,84,95):
                box((px-4,py,zh),(px+4,py,zh),22)
            box((px-6,py-2,52),(px+6,py+2,55),15)
        bar((px,y0,67),(px,y1,83),1,21)
        bar((px,y1,67),(px,y0,83),1,21)
    for py in (y0,y1):
        for zz in (z0,z1):
            box((26,py-1,zz),(188,py+1,zz+1),20)
        for k,xx in enumerate(range(27,185,10)):
            bar((xx,py,z0+1 if k%2==0 else z1-1),
                (xx+10,py,z1-1 if k%2==0 else z0+1),0,21)
            if not k%2:
                box((xx,py,z0),(xx,py,z1),22)
    for xx in range(27,188,12):
        box((xx,y0,z1),(xx+1,y1,z1),19)
    box((26,y0-2,z0-1),(188,y1+2,z0-1),16)
    for py in (y0-3,y1+3):
        bar((26,py,z1+4),(187,py,z1+4),0,21)
        for xx in range(26,188,8):
            box((xx,py,z1+1),(xx,py,z1+4),20)
    # Cockpit glazing and continuous keeper rails on the travelling carriage.
    box((133,62,109),(154,79,111),15)
    box((137,64,112),(150,77,119),20)
    box((136,63,114),(151,64,117),25)
    for xx in (138,144,149):
        box((xx,63,115),(xx+1,63,116),36)
    box((135,62,120),(151,78,121),19)
    for i in range(3):
        box((57+5*i,y0-2,z0-1),(58+5*i,y0-2,z0),19)

    # A cable-borne ladle pours into the caldera. Its steel jacket is rock-dark;
    # overhanging rings expose the changing diameter even at thumbnail scale.
    cx,cy=103,70
    box((cx-9,63,96),(cx+9,78,100),22)
    for xx in (cx-6,cx+6):
        for py in (cy-4,cy+4):
            bar((xx,py,95),(xx,py,74),0,16)
    for zz in range(59,75):
        r=4+(zz-59)//4
        disc(cx,cy,zz,zz,r,23 if zz%4 else 16)
    disc(cx,cy,75,75,8,17)
    disc(cx,cy,75,75,6,33)
    for zz in range(25,60):
        bar((cx+int(1.5*np.sin(zz*.12)),cy,zz),
            (cx+int(1.5*np.sin(zz*.12)),cy,zz),1 if zz>49 else 0,34)
    for i in range(5):
        disc(cx,cy,24,24,3+i*2,33 if i%2 else 34,2+i*2)

    # Dispatch building on its own cut bench by the near edge.
    box((154,25,32),(199,51,50),3)
    box((152,23,50),(202,53,52),17)
    box((161,31,53),(189,48,66),18)
    box((160,30,58),(190,31,62),28)
    for xx in range(162,188,5):
        box((xx,30,59),(xx+2,30,61),26)
    box((159,29,66),(191,50,68),16)
    for xx in (164,176):
        box((xx,35,69),(xx+6,43,71),17)
        for yy in (36,38,40,42):
            box((xx+1,yy,71),(xx+5,yy,71),15)
    # Switchback access walk carved down the rim, with striped landings.
    for i in range(24):
        xx=162+i
        zz=52-i
        box((xx,20,zz-1),(xx+1,24,zz),18)
        if i%4==0:
            box((xx,20,zz),(xx,20,zz+3),20)
        bar((xx,20,zz+3),(xx+1,20,zz+2),0,20)
    # Work lamps on the transfer platform; a maintenance cart and guard bollards.
    for xx,yy,zz in ((153,25,53),(199,50,53),(38,127,66),(95,127,66),(139,129,66)):
        box((xx,yy,zz),(xx,yy,zz+8),16)
        box((xx-2,yy-1,zz+8),(xx+1,yy+1,zz+9),35)
    box((194,32,53),(199,36,55),15)
    box((193,31,56),(200,37,58),20)
    box((196,32,59),(199,36,61),25)
    for xx in range(155,201,6):
        box((xx,23,53),(xx,23,55),20)
    return a


if __name__ == '__main__':
    write_scene("kiln", build(), PALETTE)
