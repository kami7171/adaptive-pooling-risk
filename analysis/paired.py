"""Draw only published formulas and the frozen table; no simulation or new CI."""
from pathlib import Path
import math,csv,json,argparse,shutil
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,Color,black,white
ROOT=Path(__file__).resolve().parent
BLUE=HexColor('#215b88'); RED=HexColor('#a54538'); GRAY=HexColor('#536270')
def txt(c,x,y,s,size=10,color=black,align='left'):
    c.setFillColor(color);c.setFont('Helvetica',size)
    getattr(c,{'left':'drawString','right':'drawRightString','center':'drawCentredString'}[align])(x,y,s)
def line(c,pts,color=black,width=1,dash=None):
    c.setStrokeColor(color);c.setLineWidth(width);c.setDash(dash or [])
    p=c.beginPath();p.moveTo(*pts[0])
    for xy in pts[1:]:p.lineTo(*xy)
    c.drawPath(p);c.setDash([])
if __name__=='__main__':
    import sys
    source=Path(sys.argv[1]);out=Path(sys.argv[2])
    data=list(csv.DictReader(source.open(encoding='utf-8-sig')));shutil.copy2(source,out/'paired_risk_source.csv')
    c=canvas.Canvas(str(out/'paired_risk.pdf'),pagesize=(540,250),invariant=1)
    for col,(loss,title,lo,hi,color,ticks) in enumerate([('ind','A. Average individual MSE',-.42,.06,BLUE,[-.4,-.3,-.2,-.1,0]),('grp','B. Group-average MSE',-.025,.17,RED,[0,.05,.10,.15])]):
        x0=107+col*265;x1=258+col*265;y0=46;y1=209
        X=lambda v:x0+(v-lo)/(hi-lo)*(x1-x0)
        txt(c,10+col*270,235,title,11)
        line(c,[(X(0),y0),(X(0),y1)],GRAY,.8,[3,3]);line(c,[(x0,y0),(x1,y0)],GRAY,.6)
        for x in ticks:
            line(c,[(X(x),y0),(X(x),y0-3)],GRAY,.5);txt(c,X(x),y0-15,f'{x:.2f}',8,align='center')
        selected=[r for r in data if r['loss']==loss]
        for j,r in enumerate(selected):
            y=193-j*39;v=float(r['difference']);a=float(r['simultaneous_lower']);b=float(r['simultaneous_upper'])
            txt(c,x0-7,y-3,f"({r['N']}, {r['T']})",8.5,align='right')
            line(c,[(X(a),y),(X(b),y)],color,1.4)
            for t in [a,b]:line(c,[(X(t),y-3),(X(t),y+3)],color,1)
            c.setStrokeColor(color);c.setFillColor(white if a<=0<=b else color);c.circle(X(v),y,3,stroke=1,fill=1)
        txt(c,(x0+x1)/2,12,'NT x (joint - feasible P)',9,align='center')
    c.save()
