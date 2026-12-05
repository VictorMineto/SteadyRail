"""Rebuild both benchmarks, visuals and machine-readable results."""
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from steadyrail.motion import register
from steadyrail.video import stabilize
from .scene import clip, W, H, N, FPS

ASSETS, RUNS = Path("assets"), Path("runs")


def write_fixture(path, stress):
    poses, references = [], []
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W,H))
    if not writer.isOpened():
        raise RuntimeError("The demo needs an MP4 encoder")
    try:
        for frame, raw, ref in clip(stress):
            writer.write(frame)
            poses.append(raw)
            references.append(ref)
    finally:
        writer.release()
    return np.array(poses), np.array(references)


def evaluate(actual, target):
    # Fixed world landmarks sample the image interior, so rotation affects the score.
    grid = np.array([[x,y,1] for x in (100,240,380) for y in (55,136,217)]).T
    residual = ((actual - target) @ grid)[:, :2]
    return np.sqrt(np.mean(np.sum(residual**2, axis=1),axis=1))


def font(size):
    return ImageFont.load_default(size=size)


def rgb(frame):
    return Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))


def visuals(source, output, mx, my, stress):
    a, b = cv2.VideoCapture(str(source)), cv2.VideoCapture(str(output))
    frames = []
    previous = None
    try:
        for i in range(N):
            ok_a, raw = a.read()
            ok_b, result = b.read()
            if not (ok_a and ok_b):
                raise ValueError("Incomplete demo")
            gray = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
            if stress and i == N//2:
                reg = register(previous,gray)
                for (x,y),keep in zip(reg.points,reg.inliers):
                    cv2.circle(raw,(round(x),round(y)),2,(120,248,105) if keep else (81,85,255),-1)
                rgb(raw).save(ASSETS/"foreground-tracks.png")
            previous = gray
            if stress or i%2:
                continue
            card = Image.new("RGB",(2*W+6,H+52),"#162a31")
            draw = ImageDraw.Draw(card)
            for left,title,color in [(0,"INPUT   /   HANDHELD","#ffc180"),(W+6,"OUTPUT   /   STABILIZED","#99dfc6")]:
                draw.rectangle((left+15,17,left+19,34),fill=color)
                draw.text((left+28,13),title,font=font(19),fill=color)
            card.paste(rgb(cv2.resize(raw[my:H-my,mx:W-mx],(W,H))),(0,52))
            card.paste(rgb(result),(W+6,52))
            frames.append(card)
    finally:
        a.release()
        b.release()
    if frames:
        frames[0].save(ASSETS/"comparison.gif",save_all=True,append_images=frames[1:],
                       duration=[80,80,90]*(len(frames)//3),loop=0,disposal=1)


def main():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(24)
    ASSETS.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    summary = {}
    fig, axes = plt.subplots(2,1,figsize=(9,4.7),sharex=True,layout="constrained")
    for ax, name in zip(axes, ("station","foreground")):
        stress = name == "foreground"
        source, output = RUNS/f"{name}.mp4", RUNS/f"{name}-steady.mp4"
        raw, target = write_fixture(source, stress)
        report, warps = stabilize(source,output)
        after = warps @ raw
        before_errors, after_errors = evaluate(raw,target), evaluate(after,target)
        for key, values in [("input_rmse_px",before_errors),("output_rmse_px",after_errors)]:
            report[key] = float(np.sqrt(np.mean(values**2)))
        summary[name] = report
        visuals(source, output, *report["crop_margins"],stress)
        t = np.arange(N)/FPS
        for poses, label, color in [(raw,"Input","#bd6842"),(after,"Stabilized","#087c76"),(target,"Intended","#24384a")]:
            x = (poses @ [W/2,H/2,1])[:,0] - W/2
            ax.plot(t,x,label=label,color=color,linewidth=1.6,linestyle="--" if label=="Intended" else "-")
        ax.set_title("Station pan" if not stress else "Passing foreground",loc="left",weight="bold")
        ax.set_ylabel("Horizontal shift (px)")
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        with (RUNS/f"{name}-errors.csv").open("w",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_seconds","raw_landmark_rmse_px","stabilized_landmark_rmse_px"])
            writer.writerows(zip(t,before_errors,after_errors))
    axes[0].legend(frameon=False,ncol=3)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(ASSETS/"trajectory.png",dpi=150)
    plt.close(fig)
    (ASSETS/"benchmark.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
