"""Protect the original hammer where head cleanup can overlap its silhouette."""
import cv2
import numpy as np


def hammer_masks(root,numbers):
    first,last=max(24,min(numbers)),min(78,max(numbers))
    if first>last:
        return {}
    anchors={
        24:[(301,318),(366,309),(464,331),(475,348),(470,413),(453,426),(301,411),(293,395)],
        36:[(266,318),(337,305),(451,334),(464,352),(454,438),(434,448),(258,423),(254,398)],
        48:[(205,338),(310,323),(443,361),(455,384),(446,472),(419,483),(211,447),(204,415)],
        60:[(160,311),(282,300),(405,352),(420,376),(410,488),(380,500),(153,453),(150,425)],
        72:[(114,190),(259,180),(300,203),(373,314),(350,455),(329,473),(111,391),(89,341)],
    }
    originals={n:cv2.imread(str(root/f"work/trial_frames/frame_{n:04d}.png"))
               for n in range(24,max(last,72)+1)}
    gray={n:cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) for n,image in originals.items()}
    yy,xx=np.mgrid[:720,:1280].astype(np.float32)
    engine=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    tracks={}
    for anchor,polygon in anchors.items():
        lo=max(24,anchor-12)
        hi=min(max(last,72),anchor+12)
        mask=np.zeros((720,1280),np.uint8)
        cv2.fillPoly(mask,[np.array(polygon,np.int32)],255)
        track={anchor:mask}
        for sequence in [range(anchor-1,lo-1,-1),range(anchor+1,hi+1)]:
            for n in sequence:
                previous=n+1 if n<anchor else n-1
                flow=engine.calc(gray[n],gray[previous],None)
                track[n]=cv2.remap(track[previous],xx+flow[:,:,0],yy+flow[:,:,1],
                                    cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        tracks[anchor]=track
    result={}
    for n in range(first,last+1):
        keys=sorted(anchors)
        a=max(k for k in keys if k<=n)
        b=min((k for k in keys if k>=n),default=a)
        if a==b:
            mask=tracks[a][n]
        else:
            mix=(n-a)/(b-a)
            mask=tracks[a][n]*(1-mix)+tracks[b][n]*mix
        core=(mask>80).astype(np.uint8)
        core=cv2.dilate(core,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        result[n]=core.astype(bool)
    return result
