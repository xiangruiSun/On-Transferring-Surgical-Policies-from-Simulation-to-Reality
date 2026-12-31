import cv2,numpy as np,sys
d,ur,vr,ul,vl,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
R=cv2.imread(d+'/right_rect.png'); L=cv2.imread(d+'/left_rect.png')
def crop(I,u0,v0):
    c=I[max(0,v0-30):v0+30,max(0,u0-50):u0+50]; c=cv2.resize(c,None,fx=6,fy=6,interpolation=cv2.INTER_NEAREST)
    for k in range(0,100,10): cv2.line(c,(k*6,0),(k*6,360),(0,255,0) if k==50 else (90,90,90),1)
    for k in range(0,60,10): cv2.line(c,(0,k*6),(600,k*6),(0,255,0) if k==30 else (90,90,90),1)
    return c
cv2.imwrite(out,np.hstack([crop(R,ur,vr),crop(L,ul,vl)]))
