"""Original procedural alpine railway illustration and ground-truth camera motion."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from steadyrail.motion import pose

W, H, FPS, N = 480, 272, 24, 108
PAD = 100


def background():
    rng = np.random.default_rng(16)
    im = Image.new("RGB", (W + 2*PAD, H + 2*PAD))
    d = ImageDraw.Draw(im)
    width, height = im.size
    for y in range(height):
        t = min(y / 290, 1)
        rgb = tuple(round(a*(1-t) + b*t) for a, b in zip((81, 137, 160), (252, 216, 166)))
        d.line((0, y, width, y), fill=rgb)
    d.ellipse((402, 121, 447, 166), fill="#ffe5ab")
    for x, y, s in [(139, 145, 1), (325, 128, .7), (525, 153, .6)]:
        for i in range(4):
            d.ellipse((x+i*10*s, y-i%2*4*s, x+(i*10+21)*s, y+5*s), fill="#f3dcbb")
    for shift, bottom, col, lit in [(0, 248, "#829baa", "#b8bec0"), (65, 266, "#536f81", "#91a4aa")]:
        d.rectangle((0, bottom, width, height), fill=col)
        for x in range(-130, width+100, 92):
            px = x + shift + int(rng.integers(-15, 16))
            peak = bottom - int(rng.integers(43, 110))
            d.polygon([(px-110,bottom),(px,peak),(px+89,bottom)], fill=col)
            d.polygon([(px,peak),(px+89,bottom),(px+41,bottom),(px+12,peak+30)], fill=lit)
            d.polygon([(px-15,peak+16),(px,peak),(px+16,peak+17),(px+6,peak+12),
                       (px+2,peak+15),(px-3,peak+9)], fill="#e1dad0")
    d.rectangle((0, 258, width, 311), fill="#7ea6a6")
    for _ in range(190):
        x, y = rng.integers(0,width), rng.integers(259,311)
        d.line((x,y,x+rng.integers(3,18),y),fill="#aac1b6")
    d.polygon([(0,302),(130,284),(208,294),(332,280),(480,289),(590,269),(width,276),
               (width,height),(0,height)],fill="#567b70")
    for x in range(0,width,7):
        y = int(300+6*math.sin(x/54))
        size = int(rng.integers(8,28))
        d.polygon([(x-size//4,y),(x,y-size),(x+size//4,y)],fill="#385f57")
    # Waterfront station, platform and signal cabin.
    for x, y, w, h in [(122,252,51,43),(208,233,99,65),(321,260,48,38),(495,245,65,57)]:
        d.rectangle((x,y,x+w,y+h),fill="#e1b080")
        d.polygon([(x-6,y),(x+10,y-15),(x+w-5,y-15),(x+w+7,y)],fill="#864c42")
        d.line((x-6,y,x+w+7,y),fill="#493e3a",width=3)
        for wx in range(x+6,x+w-5,15):
            for wy in range(y+6,y+h-9,19):
                d.rectangle((wx,wy,wx+8,wy+12),fill="#47565a")
                d.line((wx+4,wy,wx+4,wy+12),fill="#cfbd9d")
                d.line((wx-2,wy+13,wx+10,wy+13),fill="#f0cf9e",width=2)
    d.rectangle((200,296,319,301),fill="#d8c29a")
    for x in range(0,width,91):
        d.line((x,291,x,332),fill="#494f4d",width=2)
        d.line((x-15,291,x,287,x+18,292),fill="#384b49")
        d.line((x,289,x+50,294,x+91,289),fill="#44514b")
    d.rectangle((0,320,width,338),fill="#4b5352")
    for x in range(-10,width,13):
        d.line((x,324,x+9,336),fill="#a79073",width=3)
    for y in (323,334):
        d.line((0,y,width,y),fill="#d8c5a6",width=2)
    for y in range(339,height):
        d.line((0,y,width,y),fill=(43,73+int(5*math.sin(y/8)),65))
    for _ in range(900):
        x,y = rng.integers(0,width),rng.integers(340,height)
        d.line((x,y,x+2,y-2),fill="#668475")
    return im


def clip(stress=False, seed=24):
    canvas = background()
    rng = np.random.default_rng(seed)
    jitter = rng.normal(size=(N, 3))
    for i in range(1,N):
        jitter[i] = .64*jitter[i-1] + .77*jitter[i]
    jitter *= np.array([4.3, 5.3, .011])
    jitter *= np.minimum(1, np.minimum(np.arange(N), np.arange(N)[::-1])/6)[:,None]
    for i in range(N):
        im = canvas.copy()
        d = ImageDraw.Draw(im)
        x = int(103+1.9*i)
        for j in range(2):
            left = x+j*59
            d.rounded_rectangle((left,299,left+57,321),radius=4,fill="#b85643",outline="#533f39")
            d.rectangle((left+1,312,left+55,315),fill="#f4ba75")
            for wx in range(left+4,left+51,9):
                d.rectangle((wx,302,wx+6,310),fill="#b4d2c8")
            for wx in (left+8,left+48):
                d.ellipse((wx-3,318,wx+3,324),fill="#283c40")
        if stress:
            # Close passing freight wagon dominates the feature population.
            x = int(-65 + 56*math.sin(i/9)) + PAD
            y = PAD+22
            d.rectangle((x,y,x+W+25,y+H-43), fill="#97715d",outline="#483e3b",width=4)
            for bx in range(x+4,x+W+20,15):
                for by in range(y+5,y+H-50,18):
                    d.rectangle((bx,by,bx+7,by+9),fill="#5e514a",outline="#cba783")
        ref = pose(-.59*i, 0., 0.)
        dx,dy,angle = jitter[i]
        raw = pose(W/2+dx,H/2+dy,angle) @ pose(-W/2,-H/2,0) @ ref
        source = cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        frame = cv2.warpAffine(source,(raw @ pose(-PAD,-PAD,0))[:2],(W,H))
        yield frame, raw, ref
