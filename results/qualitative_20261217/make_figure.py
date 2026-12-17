from PIL import Image, ImageDraw, ImageFont
import textwrap
F='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; FB='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
fq=ImageFont.truetype(FB,30); fl=ImageFont.truetype(FB,24); fs=ImageFont.truetype(F,22); fh=ImageFont.truetype(FB,34)
W=2400; LW=470; FW=(W-LW-40)//4; FH=int(FW*0.75); PAD=14
GT='#1f5f99'; NEG='#b3541e'
def frames(v):
    out=[]
    for k in (1,4,7,10):
        im=Image.open(f'fr/{v}_{k:02d}.jpg').convert('RGB'); r=min((FW-8)/im.size[0],(FH-8)/im.size[1]); im=im.resize((int(im.size[0]*r),int(im.size[1]*r)),Image.LANCZOS)
        c=Image.new('RGB',(FW-8,FH-8),'white'); c.paste(im,((FW-8-im.size[0])//2,(FH-8-im.size[1])//2)); out.append(c)
    return out
def row(draw,img,y,v,lines,color):
    draw.rectangle([0,y,6,y+FH],fill=color)
    yy=y+8
    for t,f,cl in lines:
        for ln in textwrap.wrap(t,27 if f is fs else 26):
            draw.text((20,yy),ln,font=f,fill=cl); yy+=f.size+6
    for j,fr in enumerate(frames(v)):
        img.paste(fr,(LW+j*(FW+10),y+4))
cases=[
 ('(a)  "a man folds up a stroller"',
  [('video9696',[('Ground truth  video9696',fl,GT),('Batch 4: rank 3',fs,'black'),('GradCache-32: rank 1 / 1',fs,'black')],GT),
   ('video9755',[('Batch 4 top-1  video9755',fl,NEG),('caption: "advertisement of seat basket"',fs,'#333333')],NEG)]),
 ('(b)  "a woman pours water into her pot of meat then tomato sauce and stirs it all around while talking"',
  [('video8300',[('Ground truth  video8300',fl,GT),('Batch 4: rank 2',fs,'black'),('GradCache-32: rank 1 / 1',fs,'black')],GT),
   ('video7744',[('Batch 4 top-1  video7744',fl,NEG),('caption: "a chef stirs up some ingredients inside of a pan"',fs,'#333333')],NEG)]),
 ('(c)  "several dogs playing dead"',
  [('video9034',[('Ground truth  video9034',fl,GT),('Batch 4: rank 2',fs,'black'),('GradCache-32: rank 1 / 1',fs,'black')],GT),
   ('video8866',[('Batch 4 top-1  video8866',fl,NEG),('caption: "a news scene of the dog s exercise and diet"',fs,'#333333')],NEG)]),
 ('(d)  "a group of people are dancing in a room"  (identical caption on two test videos)',
  [('video9957',[('Query of video9957',fl,GT),('Batch 4: rank 2',fs,'black'),('GradCache-32: rank 1 / 1',fs,'black')],GT),
   ('video7202',[('Query of video7202',fl,NEG),('Batch 4: rank 1',fs,'black'),('GradCache-32: rank 2 / 2',fs,'black')],NEG)]),
]
H=60+sum(70+2*(FH+16)+30 for _ in cases)
img=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(img)
d.text((0,8),'Qualitative results on MSR-VTT 1K-A: batch 4 (Proposal) vs. GradCache-32 (seed 24 / 25)',font=fh,fill='black')
y=70
for title,rws in cases:
    d.line([(0,y-8),(W,y-8)],fill='#999999',width=2)
    d.text((0,y),textwrap.shorten(title,140),font=fq,fill='black'); y+=56
    for v,lines,col in rws:
        row(d,img,y,v,lines,col); y+=FH+16
    y+=30
img=img.crop((0,0,W,y-20))
img.save('qual.png'); print(img.size)
