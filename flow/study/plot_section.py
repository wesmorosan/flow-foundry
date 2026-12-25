"""Draw the Ember Loom comparison from sample_section.cpp's paired field export."""
import argparse
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patheffects
from matplotlib.lines import Line2D
import numpy as np


def read_fields(path):
    """Read the exported fields and the settings in the file header."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as f:
        meta = {}
        for _ in range(2):
            meta.update((k, float(v)) for k, v in
                        (entry.split("=") for entry in f.readline().strip()[2:].split(",")))
        data = np.genfromtxt(f, delimiter=",", names=True)
    width, height = int(data["x"].max())+1, int(data["z"].max())+1
    fields = {key: data[key].reshape(height,width) for key in data.dtype.names}
    return fields, meta


def draw(path, dest):
    """Plot both sections and their difference."""
    f, info = read_fields(path)
    installed, withdrawn = f["rho_installed"], f["rho_open"]
    wall_a, wall_b = f["material_installed"] != 0, f["material_open"] != 0
    shared_wall = wall_a | wall_b
    removed = wall_a & ~wall_b
    difference = abs(installed-withdrawn)
    density_max = max(installed.max(),withdrawn.max(),difference[~shared_wall].max())
    limit = np.ceil(density_max*4)/4
    norm = colors.Normalize(0,limit)
    smoke = colors.LinearSegmentedColormap.from_list("smoke", [(0,"#11191e"),(.045,"#2e292c"),(.15,"#774436"),(.4,"#be6c49"),(.73,"#ed9a65"),(1,"#ffe6ad")])
    delta = colors.LinearSegmentedColormap.from_list("difference", [(0,"#11191e"),(.045,"#1b303a"),(.16,"#275b66"),(.42,"#409a98"),(.72,"#87cfc0"),(1,"#e0f6cf")])
    paper, ink, muted = "#191817", "#f0eadd", "#bab7ae"
    solid, edge = "#41464a", "#b4d2cc"
    fig = plt.figure(figsize=(15,8.35),facecolor=paper)
    text = lambda x,y,s,**kw: fig.text(x,y,s,color=kw.pop("color",ink),**kw)
    text(.055,.949,"FLOW FOUNDRY",size=10,family="DejaVu Sans Mono",color="#ffad83")
    time = info["steps"]*info["dt"]
    text(.956,.949,f'STEP {int(info["steps"])}     {time:.2f} s     Y = {info["y_index"]+.5:g} voxels',
         family="DejaVu Sans Mono",size=10,ha="right",color=muted)
    text(.055,.87,"What the baffle changes",family="STIXGeneral",size=38)
    text(.056,.816,"A vertical section through the center injector. Both runs use the same three jets and fixed time step.",
         size=13,color=muted)
    fig.add_artist(Line2D([.055,.956],[.785,.785],transform=fig.transFigure,color="#57534b",lw=.8))

    # Crop only the visual extent. All retained vectors are sampled on a regular
    # five-voxel lattice at actual cell centers and use one physical arrow scale.
    nx, nz = f["x"]+.5, f["z"]+.5
    width, height = f["x"].max()+1, f["z"].max()+1
    ax_lefts = [.059,.371,.684]
    box_width = .268
    axes = []
    for j,(field,mask,cmap,title) in enumerate(zip(
            (installed,withdrawn,difference),(wall_a,wall_b,shared_wall),(smoke,smoke,delta),
            ("Baffle installed","Baffle withdrawn","Absolute density difference"))):
        ax = fig.add_axes([ax_lefts[j],.259,box_width,.458],facecolor="#11191e")
        axes.append(ax)
        ax.imshow(np.ma.array(field,mask=mask),origin="lower",extent=(0,width,0,height),
                  cmap=cmap,norm=norm,interpolation="nearest")
        ax.imshow(np.ma.array(np.ones_like(mask),mask=~mask),origin="lower",extent=(0,width,0,height),
                  cmap=colors.ListedColormap([solid]),vmin=0,vmax=1,interpolation="nearest")
        if j>0:
            ax.contour(nx,nz,removed.astype(float),levels=[.5],colors=[edge],linestyles="--",linewidths=.85)
        if j<2:
            tag = ("installed","open")[j]
            u,w = f["u_"+tag],f["w_"+tag]
            pick = ((f["x"]%5==2)&(f["z"]%5==1)&(field>.018)&~mask
                    &(np.hypot(u,w)>1.5)&(nx>=25)&(nx<104)&(nz>=11)&(nz<88))
            arrows=ax.quiver(nx[pick],nz[pick],u[pick],w[pick],angles="xy",scale_units="xy",scale=4.,
                             pivot="middle",color="#fffcf0",width=.0036,headwidth=3.5,
                             headlength=4,minlength=0,zorder=3)
            arrows.set_path_effects([patheffects.withStroke(linewidth=.85,foreground="#1b2228",alpha=.85)])
            if j==0:
                ax.quiverkey(arrows,.105,.925,20,"20 vox/s",labelpos="E",coordinates="axes",
                             labelcolor=ink,fontproperties={"size":8.5},labelsep=.06)
        ax.set_xlim(25,104); ax.set_ylim(9,88)
        ax.set_xticks([30,50,70,90]); ax.set_yticks([20,40,60,80])
        ax.tick_params(labelsize=9.5,colors=muted,length=3,pad=4)
        for spine in ax.spines.values(): spine.set_color("#5a5a55")
        if j==0: ax.set_ylabel("Height Z (voxels)",color=muted,fontsize=10,labelpad=2)
        else: ax.tick_params(labelleft=False)
        ax.set_xlabel("X (voxels)",color=muted,fontsize=10,labelpad=1.5)
        ax.set_title(title,loc="left",fontsize=15,pad=10,color=ink)

    # Every plate uses the same numerical range, including the unsigned change.
    for left,w,cmap,title in [(.059,.58,smoke,"Smoke density"),(.684,.268,delta,"Absolute change in density")]:
        cb=fig.add_axes([left,.166,w,.012])
        gradient=np.linspace(0,limit,256).reshape(1,-1)
        cb.imshow(gradient,extent=(0,limit,0,1),aspect="auto",cmap=cmap,norm=norm)
        cb.set_yticks([]);cb.set_xticks([0,limit*.5,limit],["0",f"{limit*.5:g}",f"{limit:g}"])
        cb.tick_params(labelsize=9,colors=muted,length=2,pad=2)
        for spine in cb.spines.values(): spine.set_visible(False)
        cb.set_title(title,loc="left",fontsize=10,pad=4,color=ink)
    ratio=info["sum_abs_diff"]/info["sum_open_density"]
    text(.057,.083,"Arrows show cell-centered X–Z velocity. Gray marks solid cells. Dashed lines outline the withdrawn keel.",
         size=10.4,color=ink)
    text(.057,.041,
         f'3D wake measurement     Σ |ρ installed − ρ open| / Σ ρ open = {ratio:.3f}   across {int(info["wake_cells"]):,} cells containing fluid in both runs.',
         size=10.4,color=muted)
    dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest,dpi=150,facecolor=paper)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fields",type=Path)
    p.add_argument("figure",type=Path)
    a=p.parse_args()
    draw(a.fields,a.figure)
