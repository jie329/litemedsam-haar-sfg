"""P6 figures. Only the predetermined images in Figs. 3 and 4 enter a model."""
import argparse
import gc
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/mpl"))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from scripts.p6_examples import illustrate
from scripts.p6_records import (B2, BENCH, C, CONTRASTS, D, EXT, LABEL, LL, MACRO, NAMES,
                                OUT, SEEDS, SFG, SOTA_MODES, SUBSETS, check_inputs, checked, load,
                                series, single, summary)

DEST = OUT / "figures"
INK, MUTED, LINE = "#142f46", "#41596b", "#d1dee4"
TEAL, OCHRE, BLUE, PLUM = "#007966", "#b35318", "#2e5894", "#835491"
COLORS = {B2: BLUE, SFG: OCHRE, LL: TEAL, C: BLUE, D: OCHRE,
          SOTA_MODES[0]: "#7457a5", SOTA_MODES[1]: "#356187", SOTA_MODES[2]: "#9f3f64"}
ERR = ["#00ca8b", "#ff604d", "#488dff"]
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelcolor": INK,
                     "text.color": INK, "axes.edgecolor": LINE, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "p6",
                     "axes.unicode_minus": True, "axes.axisbelow": True, "axes.linewidth": .7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def save(fig, key):
    fig.savefig(DEST / (key+".pdf"), dpi=600, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(DEST / (key+".png"), dpi=600, facecolor="white")
    if key == "fig1_architecture":
        fig.savefig(DEST / (key+".svg"), metadata={"Date": None})
    plt.close(fig)
    gc.collect()
    print("Saved", key, flush=True)


def panel(fig, x, y, letter, title):
    fig.text(x, y, letter, color=TEAL, weight="bold", fontsize=10.4, va="center")
    fig.text(x+.037, y, title, weight="bold", fontsize=9.6, va="center")


def architecture(db):
    fig = plt.figure(figsize=(8.15, 4.46))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(55, 0))
    ax.set_axis_off()
    meta = single(db, LL)["meta"]
    dims = meta["stage_shapes"]
    shape = lambda a: " × ".join(map(str, a[1:]))
    neck = shape(dims["neck"])
    grid = " × ".join(map(str, dims["neck"][-2:]))

    def box(x, y, w, h, title, sub="", color=INK, fill="#f0f5f8", size=7.9):
        ax.add_patch(FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0.02,rounding_size=.8",
                                    facecolor=fill, edgecolor=color, linewidth=.8, zorder=3))
        ax.text(x+w/2, y+h/2-(1.25 if sub else 0), title, ha="center", va="center",
                weight="bold", color=color, fontsize=size, zorder=4)
        if sub:
            ax.text(x+w/2, y+h/2+1.35, sub, ha="center", va="center", color=INK,
                    fontsize=7, zorder=4)

    def arrow(*pts, c=INK):
        if len(pts) > 2:
            ax.plot(*zip(*pts[:-1]), color=c, lw=1, zorder=1)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", color=c,
                                    mutation_scale=8, lw=1, shrinkA=0, shrinkB=.6, zorder=2))

    ax.text(1.5, 2.6, "A    Prompt-free segmentation", fontsize=10, weight="bold")
    ax.text(98.5, 2.6, "Tensor order   C × H × W", ha="right", fontsize=7.4, color=MUTED)
    box(1.5,5,11,7,"RGB","3 × 256²")
    box(15.5,5,19,7,"TinyViT + LoRA",f"{len(meta['lora_targets'])} sites   /   rank 4",BLUE,"#edf4fd")
    box(37.5,5,16,7,"Neck   E",neck)
    box(72.5,5,15,7,"Mask decoder","Empty prompt")
    box(90.5,5,8,7,"Mask","256²",size=7.5)
    for a,b in ((12.5,15.5),(34.5,37.5),(53.5,65.3),(69.3,72.5),(87.5,90.5)):
        arrow((a,8.5),(b,8.5))
    ax.add_patch(plt.Circle((67.3,8.5),2,facecolor="white",edgecolor=TEAL,lw=1.2))
    ax.text(67.3,8.5,"+",fontsize=12,weight="bold",color=TEAL,ha="center",va="center")
    ax.text(59.1,7.25,"identity",fontsize=7,color=MUTED,ha="center")
    ax.axhline(15, color=LINE, lw=.8, xmin=.015,xmax=.985,zorder=0)
    ax.text(1.5,18.6,"B    Feature fusion",fontsize=10,weight="bold",color=TEAL)
    ax.text(98.5,18.6,f"+{meta['sfg_params']:,} parameters",fontsize=8,weight="bold",
            color=TEAL,ha="right")
    box(2,21,27,7,"Stage 0  ·  shallow features",shape(dims["shallow"]),BLUE,"#edf4fd")
    arrow((25,12),(25,21),c=BLUE)
    box(2,31.5,27,7,"1 × 1 projection","32 channels   /   GN + GELU",TEAL,"#e4f5f0")
    arrow((15.5,28),(15.5,31.5),c=BLUE)
    box(2,42,27,7,"Haar DWT   /   stride 2","LL   ·   LH   ·   HL   ·   HH",TEAL,"#e4f5f0")
    arrow((15.5,38.5),(15.5,42),c=TEAL)
    box(35,42,23,7,"Band projection","128 → 64 channels",TEAL,"#e4f5f0")
    arrow((29,45.5),(35,45.5),c=TEAL)
    ax.text(31.9,50.65,f"128 × {grid}",ha="center",fontsize=7.1,color=TEAL)
    box(35,21,23,7,"Spatial gate   σ",f"1 × {grid}",OCHRE,"#fff1e4")
    box(35,31.5,23,7,"Channel gate   σ","GAP → 64 × 1 × 1",OCHRE,"#fff1e4")
    arrow((45.5,12),(45.5,16.8),(32,16.8),(32,24.5),(35,24.5),c=OCHRE)
    arrow((32,24.5),(32,35),(35,35),c=OCHRE)
    ax.plot(32,24.5,"o",ms=2.4,color=OCHRE)
    box(65,31.5,20,7,"Gated features",r"$F \odot g_s \odot g_c$",TEAL,"#e4f5f0")
    arrow((58,45.5),(75,45.5),(75,38.5),c=TEAL)
    ax.text(66.3,47.5,f"64 × {grid}",ha="center",color=TEAL,fontsize=7.1)
    arrow((58,24.5),(61.5,24.5),(61.5,33.5),(65,33.5),c=OCHRE)
    arrow((58,35),(59.5,35),(59.5,36.6),(65,36.6),c=OCHRE)
    box(65,21,20,7,"1 × 1 residual", "Zero initialization",TEAL,"#e4f5f0")
    arrow((75,31.5),(75,28),c=TEAL)
    arrow((67.3,21),(67.3,10.5),c=TEAL)
    ax.text(69.1,14.4,r"$\Delta E$",color=TEAL,fontsize=8)
    ax.text(87,24.5,"256 channels",fontsize=7.2,color=TEAL,va="center")
    ax.text(87,35,"Broadcast\nmultiply",fontsize=7.1,color=MUTED,va="center")
    ax.text(2,53,"Frozen TinyViT base and prompt encoder     /     Trainable LoRA, fusion and mask decoder",
            color=MUTED,fontsize=7.6)
    save(fig, "fig1_architecture")


def robustness(db):
    fig = plt.figure(figsize=(7.85,6.75))
    panel(fig,.018,.957,"A","Local robustness over three training seeds")
    scopes = [*SUBSETS, EXT, MACRO]
    fits = [(B2,"o"),(SFG,"s"),(LL,"D")]
    fig.legend([Line2D([0],[0],color=COLORS[m],marker=s,ms=4.4,lw=1.3) for m,s in fits],
               [NAMES[m] for m,s in fits], ncols=3, frameon=False, loc="upper right",
               bbox_to_anchor=(.995,.969), fontsize=8)
    for k,x0,title in (("dice",.155,"mDice   ↑"),("hd95",.602,"HD95 (px)   ↓")):
        ax = fig.add_axes([x0,.54,.364,.338])
        ax.set_title(title,loc="left",fontsize=8.1,pad=6,weight="bold")
        ax.set_yticks(range(len(scopes)),[LABEL[s] if k=="dice" else "" for s in scopes])
        ax.set_ylim(len(scopes)-.48,-.52)
        ax.axhspan(4.52,6.5,color="#eff5f5",zorder=-2)
        for i,(m,symbol) in enumerate(fits):
            values = [summary(series(db,m),s,k) for s in scopes]
            mu,sd=map(np.asarray,zip(*values))
            ax.errorbar(mu,np.arange(len(scopes))+(i-1)*.23,xerr=sd,fmt=symbol,color=COLORS[m],
                        elinewidth=1.1,ms=4.4,markeredgecolor="white",markeredgewidth=.4,capsize=2.3)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x",color=LINE,lw=.6)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.spines["left"].set_visible(False)
    fig.text(.965,.47,"Points show the mean. Bars show ±1 sample SD.",ha="right",fontsize=7.5,color=MUTED)
    panel(fig,.018,.412,"B","Seed 42 ablations   /   change in mDice (percentage points)")
    ax = fig.add_axes([.30,.069,.676,.298])
    pairs = CONTRASTS
    matrix = np.asarray([[100*(single(db,m)["scores"][s]["dice"]-single(db,n)["scores"][s]["dice"])
                          for s in scopes] for m,n in pairs])
    vmax = max(abs(matrix.min()),abs(matrix.max()))
    cmap=LinearSegmentedColormap.from_list("contrast",["#9f3b1c","#f6f8fa","#007966"])
    ax.pcolormesh(matrix, cmap=cmap, vmin=-vmax,vmax=vmax,edgecolors="white",linewidth=1)
    ax.set_xticks(np.arange(len(scopes))+.5,[LABEL[s] for s in scopes],fontsize=7.2)
    ax.set_yticks(np.arange(len(pairs))+.5, [f"{NAMES[m]} − {NAMES[n]}" for m,n in pairs], fontsize=7.3)
    ax.tick_params(length=0,pad=4)
    ax.invert_yaxis()
    for (i,j), value in np.ndenumerate(matrix):
        ax.text(j+.5,i+.5,f"{value:+.2f}",ha="center",va="center",fontsize=7.7,weight="bold",
                color="white" if abs(value)>.6*vmax else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "fig2_robustness")


def overlay(case, mode):
    pred, gt = case["pred"][mode],case["gt"]
    base = case["rgb"].astype(float)/255
    base = .45*base + .55*base.mean(-1,keepdims=True)
    for idx, mask in enumerate((gt & pred, ~gt & pred, gt & ~pred)):
        base[mask] = .23*base[mask]+.77*np.array(mpl.colors.to_rgb(ERR[idx]))
    return base


def error_key(fig, x, y):
    for i,(text,color) in enumerate(zip(("TP","FP","FN"),ERR)):
        xx=x+.064*i
        fig.add_artist(Rectangle((xx,y-.005),.014,.010,fc=color,transform=fig.transFigure))
        fig.text(xx+.019,y,text,va="center",fontsize=7.4)


def grids(cases, gate):
    selected = [c for c in cases if c["figure"] == (3 if gate else 4)]
    cols = ["Image","Reference","Prediction","Error map","Spatial gate"] if gate else [
            "Image","Reference","B2","Four + gates","PraNet-R50","Polyp-PVT","U-Net-R34"]
    w, left, margin = 7.8, .83, .09
    gap, sep, top = .032,.23,.58
    width = (w-left-margin-gap*(len(cols)-1))/len(cols)
    bottom = .73 if gate else .62
    h = top + 8*width + 7*gap + sep + bottom
    fig=plt.figure(figsize=(w,h))
    group_titles = ["Validation","ETIS small"] if gate else ["ETIS","ColonDB"]
    for j,title in enumerate(cols):
        fig.text((left+j*(width+gap)+width/2)/w,1-.38/h,title,ha="center",va="center",
                 fontsize=8 if gate else 7.6,weight="bold")
    split = 6 if gate else 4
    for i, case in enumerate(selected):
        y = h-top-(i+1)*width-gap*i-(sep if i>=split else 0)
        tag = f"#{case['rank']:03d}" if case["pool"]=="Val" else f"Q{case['percentile']:02d}"
        color = BLUE if i<split else TEAL
        fig.text(.041,(y+width*.58)/h,group_titles[int(i>=split)],va="center",ha="center",
                 fontsize=7.3,color=color,weight="bold")
        fig.text(.041,(y+width*.40)/h,tag,va="center",ha="center",fontsize=8,color=INK)
        if i==split:
            fig.add_artist(Line2D([.01,.99],[(y+width+(sep+gap)/2)/h]*2,
                                  color=LINE,transform=fig.transFigure,lw=.8))
        gt=case["gt"]
        content=[case["rgb"],gt]
        if gate:
            content.extend([case["pred"][LL],overlay(case,LL),case["rgb"]])
        else:
            content.extend(overlay(case,m) for m in (B2,*BENCH))
        for j, item in enumerate(content):
            ax=fig.add_axes([(left+j*(width+gap))/w,y/h,width/w,width/h])
            ax.set_axis_off()
            ax.imshow(item, cmap="gray",vmin=0,vmax=1,interpolation="nearest")
            if gate and j==4:
                ax.imshow(case["gate"],cmap="viridis",vmin=0,vmax=1,alpha=.62,interpolation="nearest")
    if gate:
        error_key(fig,.10,.46/h)
        fig.text(.412,.46/h,"Spatial gate",va="center",ha="right",fontsize=7.4)
        cb=fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,1),cmap="viridis"),
                        cax=fig.add_axes([.445,.43/h,.514,.085/h]),orientation="horizontal",
                        ticks=[0,.25,.50,.75,1])
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6.9,length=1.5,pad=1)
        foot="B2 validation Dice ranks 1, 10, 20, 52, 83, 114. ETIS quartiles by GT area below 7%. Fixed gate scale."
    else:
        error_key(fig,.104,.36/h)
        fig.text(.31,.36/h,"Overlays show agreement and both error directions for every model.",
                 va="center",fontsize=7.6)
        foot="Within each dataset, ascending B2 Dice at the 15th, 35th, 55th and 75th percentiles. No substitutions."
    fig.text(.5,.105/h,foot,ha="center",va="center",color=MUTED,fontsize=7.2)
    save(fig,"fig3_spatial_gate" if gate else "fig4_cross_model")


def transfer(db):
    fig=plt.figure(figsize=(7.65,6.05))
    panel(fig,.018,.96,"A","MobileSAM   /   paired mDice by seed")
    legend=[]
    for j,(s,title) in enumerate([("Val","Validation"),(EXT,"External mean"),(MACRO,"Five-set macro")]):
        ax=fig.add_axes([.087+.326*j,.64,.221,.215])
        ax.set_title(title,fontsize=8.7,weight="bold",pad=5)
        ax.set_xlim(-.28,1.28)
        ax.grid(axis="y",color=LINE,lw=.55)
        ax.margins(y=.18)
        for i,(seed,color,mark) in enumerate(zip(SEEDS,(TEAL,BLUE,OCHRE),("o","s","^"))):
            vals=[series(db,m)[i]["scores"][s]["dice"] for m in (C,D)]
            line,=ax.plot([0,1],vals,lw=1.25,c=color,marker=mark,markersize=5,markeredgecolor="white",
                          markeredgewidth=.5,label=str(seed))
            if not j:
                legend.append(line)
        ax.set_xticks([0,1],["C","D"])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=7.6)
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.99,.987),frameon=False,ncols=3,
               columnspacing=1.2,handlelength=1.3,fontsize=8)
    fig.text(.5,.554,"C   LoRA only       D   LoRA + four-band semantic gates       Separate mDice scales",
             fontsize=7.7,color=MUTED,ha="center")
    panel(fig,.018,.488,"B","Seed 42   /   accuracy and parameter count")
    fig.text(.981,.486,"Bubble area ∝ median FPS",ha="right",fontsize=7.8,color=MUTED)
    ax=fig.add_axes([.114,.105,.852,.327])
    ax.grid(axis="both",color=LINE,lw=.6)
    ax.set_xlabel("Total parameters (millions)",fontsize=8.3)
    ax.set_ylabel("Five-set macro mDice",fontsize=8.3)
    ax.set_xlim(8.3,34.4)
    ax.set_ylim(.738,.861)
    ax.set_xticks([10,15,20,25,30])
    ax.set_yticks([.75,.775,.8,.825,.85])
    items=[]
    for m in (*BENCH,C,D):
        record = db["profile"]["models"][m]
        items.append((record["total_params"]/1e6,single(db,m)["scores"][MACRO]["dice"],m,record["fps"]))
    frontier = [(x,y) for x,y,m,f in items if not any(u<=x and v>=y and (u<x or v>y) for u,v,_,_ in items)]
    ax.plot(*zip(*sorted(frontier)),color="#526c7c",ls="--",lw=.9,zorder=1)
    for x,y,m,fps in items:
        ax.scatter(x,y,s=fps*1.62,fc=COLORS[m],alpha=.88,edgecolors="white",lw=.85,zorder=2)
        offset={C:(10,-6),D:(10,2),LL:(10,9),SOTA_MODES[0]:(0,-19),
                SOTA_MODES[1]:(0,10),SOTA_MODES[2]:(-12,-12)}[m]
        ha = "center" if not offset[0] else "right" if offset[0]<0 else "left"
        ax.annotate(f"{NAMES[m]}   {fps:.1f}",(x,y),xytext=offset,textcoords="offset points",
                    ha=ha,color=COLORS[m],weight="bold",fontsize=7.5)
    fig.text(.5,.014,"Dashes mark the two-objective Pareto frontier. Labels give RTX 4060 FPS at batch 1, FP16 AMP.",
             ha="center",fontsize=7.5,color=MUTED)
    save(fig,"fig5_transfer_efficiency")


def verify_examples():
    paths = ["case_selection.csv", "validation_gate_six.csv"]
    paths.extend(f"{key}.{ext}" for key in ("fig3_spatial_gate", "fig4_cross_model")
                 for ext in ("pdf", "png"))
    locks = {name: h for h, name in (line.split("  ", 1) for line in
             (OUT / "SHA256SUMS").read_text(encoding="utf-8").splitlines())}
    for name in paths:
        checked(DEST / name, locks["outputs/p6/figures/" + name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-examples", action="store_true",
                        help="Validate and retain the original Figs. 3 and 4 without inference")
    args = parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    db=load()
    if args.reuse_examples:
        verify_examples()
    architecture(db)
    robustness(db)
    transfer(db)
    if not args.reuse_examples:
        cases=illustrate(db,DEST)
        grids(cases,True)
        grids(cases,False)
    check_inputs(db["pins"])
    print("All source locks unchanged")


if __name__ == "__main__":
    main()
