"""Render the implemented v3 architectures as a reproducible research figure.

No model weights or dataset are required. Waveform, spectrogram, feature maps and
prototype glyphs are schematic illustrations, not measurements or learned maps.
The SVG preserves editable text; the PNG is used by the GitHub README.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
INK = "#17283f"
MUTED = "#52647a"
BLUE = "#3567a4"
TEAL = "#087e80"
PURPLE = "#7852a4"
ORANGE = "#ae6528"
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 15.8))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.patch.set_facecolor("white")
    ax.set(xlim=(0, 1800), ylim=(1580, 0), aspect="equal")
    ax.axis("off")

    def text(x, y, value, size=14, color=INK, weight="normal", ha="left"):
        return ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                       va="center", ha=ha, linespacing=1.45)

    def line(points, color=MUTED, arrow=True, dashed=False, lw=1.6):
        xs, ys = zip(*points)
        if len(points) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=lw,
                    linestyle="--" if dashed else "-", solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(points[-2], points[-1],
            arrowstyle="-|>" if arrow else "-", mutation_scale=15,
            linewidth=lw, color=color, linestyle="--" if dashed else "-"))

    def box(x, y, w, h, title, detail="", color=BLUE, fill="#f2f6fc", size=15):
        ax.add_patch(FancyBboxPatch((x,y), w,h,boxstyle="round,pad=0,rounding_size=7",
                                   facecolor=fill, edgecolor=color, linewidth=1.5))
        if detail:
            text(x+w/2, y+30, title, size, color, "bold", "center")
            text(x+w/2, y+h/2+17, detail, 13, INK, ha="center")
        else:
            text(x+w/2, y+h/2, title, size, color, "bold", "center")

    def section(y, letter, title, subtitle, color=BLUE):
        text(60,y,letter,18,color,"bold")
        text(100,y,title,18,INK,"bold")
        text(100,y+31,subtitle,13,MUTED)

    def divider(y):
        ax.plot([60,1740],[y,y],color="#dce3ec",lw=1)

    text(60,42,"Final architectures for prototype-based bird recognition",24,weight="bold")
    text(60,78,"BirdCLEF+ 2026  /  v3 focal experiments  /  SE and Slot Attention",14,MUTED)
    text(1738,78,"Shared encoder; independently trained variants",13,MUTED,ha="right")

    section(126,"A","Shared audio encoder","The pretrained AudioProtoPNet backbone stays frozen in every variant.")

    # Illustrative audio and spectrogram are deliberately generated, not attributed to the dataset.
    x=np.linspace(0,1,480)
    envelope=np.exp(-((x-.28)/.075)**2)+.65*np.exp(-((x-.69)/.11)**2)
    wave=envelope*(np.sin(2*np.pi*(18*x+13*x*x))+.28*np.sin(2*np.pi*64*x))
    ax.plot(70+205*x,242-29*wave,color=BLUE,lw=1.05)
    ax.plot([70,275],[242,242],color=BLUE,lw=.5,alpha=.35)
    text(172,193,"Audio window",15,weight="bold",ha="center")
    text(172,310,"5 s · mono · 32 kHz",13,MUTED,ha="center")
    line([(292,242),(342,242)])

    t,f=np.meshgrid(np.linspace(0,1,150),np.linspace(0,1,68))
    rng=np.random.default_rng(42)
    spec=.1*rng.random(t.shape)
    for center in [.22,.48,.74]:
        spec+=np.exp(-((t-center)/.055)**2)*np.exp(-((f-(.28+.30*t))/.035)**2)
        spec+=.55*np.exp(-((t-center)/.055)**2)*np.exp(-((f-(.48+.33*t))/.045)**2)
    ax.imshow(spec,extent=(360,615,284,204),cmap="magma",aspect="auto",interpolation="nearest")
    text(487,193,"Log-mel spectrogram",15,weight="bold",ha="center")
    text(487,310,"256 mel bands · FFT 2048 · hop 256",13,MUTED,ha="center")
    line([(633,242),(700,242)])

    for shift in [16,8,0]:
        ax.add_patch(Rectangle((728+shift,210-shift),92,66,facecolor="#e7edf6",
                              edgecolor=BLUE,lw=1.2))
    text(965,220,"APN ConvNeXt",16,BLUE,"bold",ha="center")
    text(965,252,"pretrained feature extractor",13,ha="center")
    text(965,281,"FROZEN",12,BLUE,"bold",ha="center")
    line([(1105,242),(1170,242)])

    for shift in [18,9,0]:
        ax.add_patch(Rectangle((1190+shift,208-shift),135,72,facecolor="#eef2f7",edgecolor=BLUE,lw=1))
    for col in range(1,8):
        ax.plot([1190+col*135/8]*2,[208,280],color="#bbcadd",lw=.6)
    for row in range(1,4):
        ax.plot([1190,1325],[208+row*18]*2,color="#bbcadd",lw=.6)
    text(1535,213,"Patch features F",16,BLUE,"bold",ha="center")
    text(1535,248,"1024 × 8 × 19",16,ha="center")
    text(1535,280,"N = 152 patches · D = 1024",13,MUTED,ha="center")
    text(60,346,"Illustrative audio and feature glyphs; tensor dimensions follow the saved notebook run.",12,MUTED)
    divider(370)

    section(406,"B","SE · channel reweighting","A learned gate adjusts feature channels before matching the class prototypes.",TEAL)
    box(60,497,180,88,"Features F",color=BLUE)
    line([(240,541),(300,541)],TEAL)
    box(300,476,405,130,"Squeeze-and-Excitation",
        "Mean over patches → 1024 → 64 → 1024\nReLU + sigmoid → channel weights g",TEAL,"#eef9f5")
    line([(705,541),(757,541)],TEAL)
    box(757,497,185,88,"F′ = F ⊙ g",color=TEAL,fill="#eef9f5")
    # Input features bypass the gate and are multiplied by its output weights.
    line([(150,497),(150,464),(849,464),(849,497)],TEAL)
    line([(942,541),(995,541)],TEAL)
    box(995,476,295,130,"Prototype matching","5 prototypes per class\nCosine similarity at each patch",TEAL,"#eef9f5")
    line([(1290,541),(1342,541)],TEAL)
    box(1342,476,398,130,"Window logits","Max over patches for each prototype\nNon-negative weighted sum + bias",TEAL,"#eef9f5")
    text(60,641,"TRAINING",11,TEAL,"bold")
    text(180,641,"Masked asymmetric classification loss + within-class prototype orthogonality",13,MUTED)
    divider(680)

    section(719,"C","Slot Attention · two implementations","Six slots compete over patches and refine their representations for three iterations.",PURPLE)
    text(60,786,"C1  BGS · dynamic background slots",15,PURPLE,"bold")
    box(60,854,250,113,"Features + adapter","1024 → 128 → 1024\nResidual correction",PURPLE,"#f6f2fa")
    # Both branches receive the adapted features, not separate acoustic inputs.
    line([(310,910),(345,910),(345,852),(390,852)],PURPLE)
    line([(345,910),(345,988),(390,988)],PURPLE)
    box(390,807,316,90,"Class-prototype matches","Cosine similarity per patch",PURPLE,"#f6f2fa")
    box(390,929,316,118,"Background slots","Slot Attention: 6 × 256\nProject to 1024; match patches",PURPLE,"#f6f2fa")
    line([(706,852),(754,852),(754,901),(803,901)],PURPLE)
    line([(706,988),(754,988),(754,935),(803,935)],PURPLE)
    box(803,854,392,125,"Background competition","s′ = s · sigmoid((s − b) / τ)\nτ = 0.05",PURPLE,"#f6f2fa")
    line([(1195,916),(1248,916)],PURPLE)
    box(1248,854,492,125,"Window logits","Max gated matches over patches\nNon-negative weighted sum + bias",PURPLE,"#f6f2fa")
    text(803,1014,"s: class-prototype similarity · b: best background similarity",12,MUTED)
    text(60,1082,"TRAINING",11,PURPLE,"bold")
    text(180,1082,"Masked asymmetric classification loss + within-class prototype orthogonality",13,MUTED)

    ax.plot([60,1740],[1115,1115],color="#ece5f3",lw=1)
    text(60,1154,"C2  SLOT · classify the learned slot representations",15,PURPLE,"bold")
    box(60,1205,230,100,"Patch features","152 × 1024",BLUE)
    line([(290,1255),(350,1255)],PURPLE)
    box(350,1205,370,100,"Slot Attention","6 dynamic slots × 256 features",PURPLE,"#f6f2fa")
    line([(720,1255),(780,1255)],PURPLE)
    box(780,1205,490,100,"Slot-to-class similarities","Learned class vectors + background\nScaled cosine similarity + bias",PURPLE,"#f6f2fa")
    line([(1270,1255),(1330,1255)],PURPLE)
    box(1330,1205,410,100,"Window logits","Max over slots for each class\nOmit the background output",PURPLE,"#f6f2fa")
    text(60,1349,"TRAINING",11,PURPLE,"bold")
    text(180,1349,"Best-slot matching loss + reconstruction of the patch features",13,MUTED)
    divider(1390)

    text(60,1426,"READOUT",12,ORANGE,"bold")
    text(200,1426,"For each variant independently",15,weight="bold")
    text(640,1426,"Window logits",14)
    line([(825,1426),(878,1426)],ORANGE)
    text(905,1426,"Sigmoid",14)
    line([(1025,1426),(1078,1426)],ORANGE)
    text(1105,1426,"Max over windows",14)
    line([(1350,1426),(1403,1426)],ORANGE)
    text(1430,1426,"Clip ROC-AUC",15,ORANGE,"bold")

    text(60,1487,"Blue: input / frozen encoder",12,BLUE)
    text(480,1487,"Teal / purple: trainable heads",12,TEAL)
    text(960,1487,"Reported metric: macro ROC-AUC over the selected bird classes",12,MUTED)
    text(60,1526,"SE and BGS use class prototypes; SLOT learns class vectors in slot space. Each architecture produces its own predictions.",12,MUTED)

    for suffix, kwargs in [("svg",{}),("png",{"dpi":200})]:
        fig.savefig(OUT / f"v3_architecture.{suffix}",facecolor="white",**kwargs)
    plt.close(fig)


if __name__ == "__main__":
    main()
