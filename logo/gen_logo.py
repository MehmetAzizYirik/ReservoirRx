import math,os,subprocess
HERE=os.path.dirname(os.path.abspath(__file__))
NAVY,TEAL,MID='#10293f','#14b0d6','#135f8e'
cx,cy=96,96
def pt(r,a): return cx+r*math.cos(math.radians(a)),cy+r*math.sin(math.radians(a))
hexa=[pt(44,a) for a in range(-90,270,60)]
# bonds: benzene-like ring with alternate double bonds, plus spokes to a central hub
b=''
for i,(x,y) in enumerate(hexa):
    x2,y2=hexa[(i+1)%6]
    b+=f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{NAVY}" stroke-width="5" stroke-linecap="round"/>'
    if i%2==0:
        mx,my=(x+x2)/2,(y+y2)/2; dx,dy=cx-mx,cy-my; d=math.hypot(dx,dy); ox,oy=dx/d*8,dy/d*8
        tx,ty=(x2-x)*.22,(y2-y)*.22
        b+=f'<line x1="{x+ox+tx:.1f}" y1="{y+oy+ty:.1f}" x2="{x2+ox-tx:.1f}" y2="{y2+oy-ty:.1f}" stroke="{NAVY}" stroke-width="3.5" stroke-linecap="round"/>'
nodes=''.join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{NAVY}" stroke="#fff" stroke-width="2.5"/>' for x,y in hexa)
# feedback loop: a heavy arc around the molecule that returns into itself
R=78; a0,a1=-58,-352
x0,y0=pt(R,a0); x1,y1=pt(R,a1)
arc=f'<path d="M {x0:.1f} {y0:.1f} A {R} {R} 0 1 0 {x1:.1f} {y1:.1f}" fill="none" stroke="{TEAL}" stroke-width="11" stroke-linecap="butt"/>'
ta=math.radians(a1+90)  # tangent at the arc end, pointing along the travel
tip=pt(R,a1-24)
# arrow head
hx,hy=pt(R,a1)
tx,ty=tip
nx,ny=math.cos(math.radians(a1)),math.sin(math.radians(a1))
head=f'<polygon points="{hx+nx*16:.1f},{hy+ny*16:.1f} {hx-nx*16:.1f},{hy-ny*16:.1f} {tx:.1f},{ty:.1f}" fill="{TEAL}"/>'
hub=f'<circle cx="{cx}" cy="{cy}" r="11" fill="{TEAL}"/>'
emblem=b+nodes+arc+head+hub
word=f'''<text x="200" y="104" font-family="'Avenir Next','Helvetica Neue',Arial,sans-serif" font-weight="700" font-size="68" letter-spacing="-1" fill="{NAVY}">Reservoir<tspan fill="{TEAL}" font-weight="800">Rx</tspan></text>
<text x="202" y="138" font-family="'Avenir Next','Helvetica Neue',Arial,sans-serif" font-weight="500" font-size="19.5" letter-spacing="0.6" fill="#51657a">from molecules to brains</text>'''
full=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 192" width="640" height="192">{emblem}{word}</svg>'
mark=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 192 192" width="192" height="192">{emblem}</svg>'
open(os.path.join(HERE,'ReservoirRx_logo.svg'),'w').write(full); open(os.path.join(HERE,'ReservoirRx_mark.svg'),'w').write(mark)
chrome='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
for name,w,h in (('ReservoirRx_logo',640,192),('ReservoirRx_mark',192,192)):
    svg=open(os.path.join(HERE,name+'.svg')).read()
    html=os.path.join(HERE,name+'.html'); open(html,'w').write(f'<!doctype html><html><body style="margin:0;background:transparent">{svg}</body></html>')
    subprocess.run([chrome,'--headless=new','--disable-gpu','--force-device-scale-factor=4','--default-background-color=00000000',f'--window-size={w},{h}',f'--screenshot={os.path.join(HERE,name+".png")}','file://'+html],capture_output=True,timeout=60)
    os.remove(html)
