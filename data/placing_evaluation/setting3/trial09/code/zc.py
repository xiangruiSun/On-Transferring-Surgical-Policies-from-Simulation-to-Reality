import cv2,numpy as np,sys
d,u,v,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
R=cv2.imread(d+'/right_rect.png'); L=cv2.imread(d+'/left_rect.png')
def crop(I,u0,v0):
    x0=max(0,u0-120); y0=max(0,v0-70); c=I[y0:y0+140,x0:x0+240].copy(); c=cv2.resize(c,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
    for x in range((x0//10+1)*10,x0+240,10): cv2.line(c,((x-x0)*3,0),((x-x0)*3,420),(255,255,255) if x%50==0 else (90,90,90),1); 
    for y in range((y0//10+1)*10,y0+140,10): cv2.line(c,(0,(y-y0)*3),(720,(y-y0)*3),(255,255,255) if y%50==0 else (90,90,90),1)
    for x in range((x0//50+1)*50,x0+240,50): cv2.putText(c,str(x),((x-x0)*3+2,14),0,0.45,(255,255,0),1)
    for y in range((y0//50+1)*50,y0+140,50): cv2.putText(c,str(y),(2,(y-y0)*3-3),0,0.45,(255,255,0),1)
    return c
cv2.imwrite(out,np.vstack([crop(R,u,v),crop(L,u-int(sys.argv[5]) if len(sys.argv)>5 else u-180,v+2)]))
