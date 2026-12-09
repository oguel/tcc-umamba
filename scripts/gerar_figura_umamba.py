from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import argparse
p=argparse.ArgumentParser(description='Gera os diagramas autorais; não executa redes.')
p.add_argument('--saida',required=True)
p.add_argument('--fontes',default='C:/Windows/Fonts',help='Pasta contendo arial.ttf e arialbd.ttf; não são redistribuídas neste pacote.')
args=p.parse_args()
W=Path(args.saida)
W.mkdir(parents=True,exist_ok=True)
FONT=Path(args.fontes)
def font(size,bold=False):return ImageFont.truetype(str(FONT/('arialbd.ttf' if bold else 'arial.ttf')),size)
def canvas(h):
    im=Image.new('RGB',(1800,h),'white');return im,ImageDraw.Draw(im)
def box(draw,xy,lines,fill='#f0f3f5',size=32):
    draw.rounded_rectangle(xy,16,fill=fill,outline='#27333b',width=3)
    if isinstance(lines,str):lines=lines.split('\n')
    y=(xy[1]+xy[3])/2-len(lines)*(size+11)/2
    for i,line in enumerate(lines):
        f=font(size,i==0);b=draw.textbbox((0,0),line,font=f)
        draw.text(((xy[0]+xy[2]-(b[2]-b[0]))/2,y+i*(size+11)),line,font=f,fill='#15222a')
def arrow(draw,points,color='#27333b',width=5):
    draw.line(points,fill=color,width=width)
    x,y=points[-1];a,b=points[-2];import math
    t=math.atan2(y-b,x-a);l=19
    draw.polygon([(x,y),(x-l*math.cos(t-.5),y-l*math.sin(t-.5)),(x-l*math.cos(t+.5),y-l*math.sin(t+.5))],fill=color)


import html
SVG=[]
OriginalDraw=ImageDraw.Draw
class PublicDraw:
    def __init__(self,im):self.d=OriginalDraw(im)
    def textbbox(self,*a,**k):return self.d.textbbox(*a,**k)
    def rounded_rectangle(self,xy,radius,fill,outline,width):
        self.d.rounded_rectangle(xy,radius,fill=fill,outline=outline,width=width)
        x,y,a,b=xy;SVG.append(f'<rect x="{x}" y="{y}" width="{a-x}" height="{b-y}" rx="{radius}" fill="{fill}" stroke="{outline}" stroke-width="{width}"/>')
    def line(self,points,fill,width):
        self.d.line(points,fill=fill,width=width);pts=' '.join(f'{x},{y}' for x,y in points)
        SVG.append(f'<polyline points="{pts}" fill="none" stroke="{fill}" stroke-width="{width}"/>')
    def polygon(self,points,fill):
        self.d.polygon(points,fill=fill);pts=' '.join(f'{x},{y}' for x,y in points);SVG.append(f'<polygon points="{pts}" fill="{fill}"/>')
    def text(self,xy,text,font,fill):
        self.d.text(xy,text,font=font,fill=fill);x,y=xy
        weight='bold' if 'bold' in font.getname()[1].lower() else 'normal'
        SVG.append(f'<text x="{x}" y="{y+font.size}" font-family="Arial, sans-serif" font-size="{font.size}" font-weight="{weight}" fill="{fill}">{html.escape(text)}</text>')
ImageDraw.Draw=PublicDraw

im,g=canvas(1550)
box(g,(60,25,780,145),['Entrada multiespectral','4 canais · 256 × 256 pixels'])
box(g,(60,195,780,315),['Etapa convolucional inicial','4 → 16 canais'])
arrow(g,[(420,145),(420,195)])
ys=[370,620,870,1120]
for i,(c,n,res,y) in enumerate(zip([16,32,64,128],[2,2,1,1],[256,128,64,32],ys)):
    lines=[f'Codificador · nível {i+1}',f'{res} × {res} · {c} canais · {n} '+('bloco' if n==1 else 'blocos')]
    if i in [1,3]:lines.append(f'Mamba · dimensão {c}')
    box(g,(60,y,780,y+165),lines,fill='#e5efeb' if i in [1,3] else '#f0f3f5')
    arrow(g,[(420,315 if i==0 else ys[i-1]+165),(420,y)])
for j,(y,res,c,n) in enumerate(zip(ys[:3],[256,128,64],[16,32,64],[1,2,2])):
    box(g,(1020,y,1740,y+165),[f'Decodificador · {res} × {res}',f'{c} canais · {n} '+('bloco residual' if n==1 else 'blocos residuais'),'Ampliação sem conexão de atalho' if j==0 else 'Ampliação + concatenação'],size=31)
    if j>0:arrow(g,[(780,y+82),(1020,y+82)],color='#506b79')
    if j<2:arrow(g,[(1380,ys[j+1]),(1380,y+165)])
arrow(g,[(780,1202),(1380,1202),(1380,1035)])
box(g,(1020,195,1740,315),['Convolução de saída 1 × 1','1 escore por pixel · 256 × 256'])
arrow(g,[(1380,370),(1380,315)])
g.text((75,1350),'Setas horizontais: características combinadas na reconstrução.',font=font(31),fill='#15222a')
g.text((75,1400),'Blocos por estágio; a etapa inicial é contada separadamente.',font=font(31),fill='#15222a')
g.text((75,1450),'Mamba nos níveis 2 e 4: regra intercalada do código de origem.',font=font(31),fill='#15222a')
im.save(W/'arquitetura_umamba.png')
(W/'arquitetura_umamba.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="1550" viewBox="0 0 1800 1550"><rect width="1800" height="1550" fill="white"/>'+''.join(SVG)+'</svg>',encoding='utf-8')

