"""Pixel-only observation of the official local game canvas."""
from dataclasses import dataclass
import math
from pathlib import Path
import cv2
import numpy as np

@dataclass
class SeenTank:
    x: float
    y: float
    angle: float
    confidence: float

@dataclass
class Frame:
    width: int
    height: int
    walls: list
    me: SeenTank
    enemy: SeenTank
    bullets: list
    bounds: tuple


def decode(raw):
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def components(mask):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [(stats[i], centers[i], labels == i) for i in range(1,count)]


def blue_buttons(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (95,140,90), (130,255,255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
    return [(int(s[0]),int(s[1]),int(s[2]),int(s[3]))
            for s,_,_ in components(mask) if s[4]>700 and s[2]>60 and s[3]>15]


class Vision:
    def __init__(self):
        self.label = cv2.imread(str(Path(__file__).with_name("laika-label.png")))
        self.previous = None
        self.stamp = None

    def observe(self, image, stamp):
        if any(y < image.shape[0] * .80 for _,y,_,_ in blue_buttons(image)):
            return None
        if image.shape[0]<450 or self.label is None:
            return None
        match=cv2.matchTemplate(image[390:],self.label,cv2.TM_CCOEFF_NORMED)
        if float(match.max()) < .72:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        spread = image.max(axis=2).astype(int)-image.min(axis=2).astype(int)
        wall_mask = ((gray>65)&(gray<160)&(spread<12)).astype(np.uint8)*255
        horizontal = cv2.morphologyEx(wall_mask, cv2.MORPH_OPEN, np.ones((1,42),np.uint8))
        vertical = cv2.morphologyEx(wall_mask, cv2.MORPH_OPEN, np.ones((42,1),np.uint8))
        lines = horizontal|vertical
        eligible = [s for s,_,_ in components(lines)
                    if (s[2]>30 or s[3]>30) and s[1]+s[3] < image.shape[0]*.77]
        if not eligible:
            return None
        x=min(int(s[0]) for s in eligible)
        y=min(int(s[1]) for s in eligible)
        right=max(int(s[0]+s[2]) for s in eligible)
        bottom=max(int(s[1]+s[3]) for s in eligible)
        w,h=right-x,bottom-y
        if w<image.shape[1]*.35 or h<100:
            return None
        roi=image[y:y+h,x:x+w]
        hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
        colored=cv2.inRange(hsv,(0,130,70),(179,255,255))
        colored[:45,max(0,w-45):]=0
        mine=[(s,c,m) for s,c,m in components(colored) if 65<s[4]<1400 and 5<s[2]<60 and 5<s[3]<60]
        if not mine:
            return None
        st,center,mask=max(mine,key=lambda item:item[0][4])
        pixels=np.column_stack(np.where(mask))[:,::-1].astype(float)
        mean=pixels.mean(axis=0)
        _,vectors=np.linalg.eigh(np.cov(pixels.T))
        axis=vectors[:,-1]
        projections=(pixels-mean)@axis
        if np.mean(projections**3)<0:
            axis=-axis
        distance=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,3)
        cy,cx=np.unravel_index(distance.argmax(),distance.shape)
        angle=math.atan2(axis[1],axis[0])
        me=SeenTank(float(cx),float(cy),angle,.8)
        grey=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        saturation=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)[:,:,1]
        dark=((grey>18)&(grey<91)&(saturation<60)).astype(np.uint8)
        dark[max(0,cy-22):cy+23,max(0,cx-22):cx+23]=0
        enemies=[(s,c,m) for s,c,m in components(dark) if 55<s[4]<1400 and 9<s[2]<50 and 9<s[3]<50]
        if not enemies:
            return None
        es,ec,_=max(enemies,key=lambda item:item[0][4])
        enemy=SeenTank(float(ec[0]),float(ec[1]),0,.7)
        rectangles=[]
        for grid in (horizontal[y:y+h,x:x+w],vertical[y:y+h,x:x+w]):
            for s,_,_ in components(grid):
                a,b,c,d,area=[int(v) for v in s]
                if area>25:
                    rectangles.append((a,b,a+c,b+d))
        bullet_mask=((grey<35)&(saturation<80)).astype(np.uint8)
        bullets=[]
        dt=stamp-self.stamp if self.stamp is not None else 0
        for s,c,_ in components(bullet_mask):
            if not 3<=s[4]<=45 or max(s[2],s[3])>10:
                continue
            if math.dist(c,(cx,cy))<20 or math.dist(c,ec)<20:
                continue
            vx=vy=0
            if self.previous and self.previous.bounds==(x,y,w,h) and .01<dt<.5:
                nearest=min(self.previous.bullets,key=lambda b:math.dist(c,b[:2]),default=None)
                if nearest is not None and math.dist(c,nearest[:2])<40:
                    vx=(c[0]-nearest[0])/dt
                    vy=(c[1]-nearest[1])/dt
            bullets.append((float(c[0]),float(c[1]),float(vx),float(vy)))
        frame=Frame(w,h,rectangles,me,enemy,bullets,(x,y,w,h))
        self.previous,self.stamp=frame,stamp
        return frame
