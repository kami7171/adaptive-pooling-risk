"""Vector figures for the reporting-scale section. No new simulations."""
import csv
import math
from pathlib import Path
from statistics import NormalDist
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

root=Path(__file__).resolve().parent
normal=NormalDist()
out=Canvas(__import__('sys').argv[1],pagesize=(500,160))
def label(x,y,s,size=8,bold=False):
    out.setFillColor(HexColor('#263444'))
    out.setFont('Helvetica-Bold' if bold else 'Helvetica',size)
    out.drawString(x,y,s)
def line(x,y,X,Y,color,width=1):
    out.setStrokeColor(HexColor(color))
    out.setLineWidth(width)
    out.line(x,y,X,Y)
def frame(left,lo,hi,ylo,yhi,xt,yt):
    def X(v):return left+28+195*(v-lo)/(hi-lo)
    def Y(v):return 33+94*(v-ylo)/(yhi-ylo)
    for v in yt:
        line(X(lo),Y(v),X(hi),Y(v),'#dae1e4',.5)
        label(left,Y(v)-2,f'{v:g}',7)
    line(X(lo),Y(ylo),X(lo),Y(yhi),'#66737c',.7)
    for v in xt:
        line(X(v),Y(ylo),X(v),Y(ylo)-3,'#66737c',.7)
        label(X(v)-2,Y(ylo)-12,str(v),7)
    return X,Y
def trace(x,y,arr,color):
    for (a,b),(c,d) in zip(arr,arr[1:]):
        line(x(a),y(b),x(c),y(d),color,1.7)

label(1,149,'A. Binding, common covariance',10,True)
label(1,135,'Limiting crossover size (below 1: no admissible crossover)',8)
X,Y=frame(1,0,5,-3,5,list(range(6)),[-3,-1,1,3,5])
arr=[]
for i in range(151):
    c=i/30
    prob=normal.cdf(c/math.sqrt(2))
    m2=(c*c+2)*prob+math.sqrt(2)*c*normal.pdf(c/math.sqrt(2))
    arr.append((c,1+math.pi-4*math.pi*prob/m2))
line(X(0),Y(1+math.pi),X(5),Y(1+math.pi),'#9b8055',.9)
trace(X,Y,arr,'#126367')
label(12,4,'Local heterogeneity c',8)
label(257,149,'B. Frozen two-type design, T = 8,192',10,True)
label(257,135,'Risk difference, NT scale (joint minus target-preserving)',8)
X,Y=frame(257,1,10,-.32,.10,[1,2,4,6,8,10],[-.3,-.2,-.1,0,.1])
line(X(1),Y(0),X(10),Y(0),'#777777',.9)
with (root/'all_subset_sizes.csv').open() as f: rows=list(csv.DictReader(f))
for n,col,lpos in [(64,'#126367',285),(256,'#964e39',357)]:
    arr=[(int(r['m']),float(r['delta'])) for r in rows if int(r['N'])==n and int(r['T'])==8192 and int(r['m'])<=10]
    trace(X,Y,arr,col)
    for m,v in arr:
        out.setFillColor(HexColor(col));out.circle(X(m),Y(v),1.45,stroke=0,fill=1)
    line(lpos,7,lpos+9,7,col,1.7)
    label(lpos+12,5,f'N = {n}',7)
out.showPage()
out.save()
