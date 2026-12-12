"""Dependency-free training charts (SVG) and animated policy rollouts (GIF)."""
from pathlib import Path
import struct
import numpy as np


def save_training_plot(rewards, path, losses=None, window=10):
    """Write an SVG reward curve, refreshed after every training episode."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 900, 480; left, right, top, bottom = 75, 25, 35, 55
    plot_w, plot_h = width-left-right, height-top-bottom
    vals = np.asarray(rewards, dtype=float); lo=float(vals.min()); hi=float(vals.max())
    if hi == lo: hi = lo + 1
    avg = np.convolve(vals, np.ones(min(window,len(vals)))/min(window,len(vals)), mode='valid')
    def points(arr, offset=0, minimum=None, maximum=None):
        mn=lo if minimum is None else minimum; mx=hi if maximum is None else maximum
        if mx == mn: mx=mn+1
        count=max(1,len(arr)-1)
        return ' '.join(f'{left+(i+offset)*plot_w/max(1,len(vals)-1):.1f},{top+plot_h-(v-mn)/(mx-mn)*plot_h:.1f}' for i,v in enumerate(arr))
    raw=points(vals)
    offset=len(vals)-len(avg)
    smooth=points(avg,offset)
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="#0b1220"/>',
         '<text x="75" y="25" fill="#e5eefc" font-family="Arial" font-size="18">Training progress: episode return</text>']
    for i in range(5):
        y=top+i*plot_h/4; value=hi-i*(hi-lo)/4
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#263449"/>')
        svg.append(f'<text x="8" y="{y+4:.1f}" fill="#9fb0c5" font-family="Arial" font-size="12">{value:.0f}</text>')
    svg += [f'<polyline fill="none" stroke="#49a6ff" stroke-width="1.5" opacity=".45" points="{raw}"/>',
            f'<polyline fill="none" stroke="#54e0b2" stroke-width="3" points="{smooth}"/>',
            f'<text x="{left}" y="{height-16}" fill="#9fb0c5" font-family="Arial" font-size="13">Episode 1</text>',
            f'<text x="{width-right-90}" y="{height-16}" fill="#9fb0c5" font-family="Arial" font-size="13">Episode {len(vals)}</text>',
            '<rect x="620" y="42" width="12" height="4" fill="#49a6ff"/><text x="638" y="48" fill="#9fb0c5" font-family="Arial" font-size="12">episode return</text>',
            '<rect x="760" y="42" width="12" height="4" fill="#54e0b2"/><text x="778" y="48" fill="#9fb0c5" font-family="Arial" font-size="12">moving average</text>']
    if losses:
        loss=np.asarray(losses,dtype=float); low=float(loss.min()); high=float(loss.max()) or 1
        svg.append(f'<text x="{left}" y="{height-36}" fill="#ffc857" font-family="Arial" font-size="12">Latest mean training loss: {loss[-1]:.4f}</text>')
    svg.append('</svg>'); path.write_text('\n'.join(svg),encoding='utf-8')


# Small 16-color palette, RGB triples. GIF requires a power-of-two color table.
PALETTE=[(11,18,32),(40,52,70),(90,105,122),(210,218,228),(255,255,255),(220,65,65),(65,210,135),(255,190,70),(50,150,240),(130,90,190),(60,70,85),(24,31,45),(110,125,145),(240,130,65),(30,120,90),(180,65,110)]
W,H=280,220

def _rect(p,x,y,w,h,color):
    x0=max(0,int(x)); x1=min(W,int(x+w)); y0=max(0,int(y)); y1=min(H,int(y+h))
    for yy in range(y0,y1): p[yy*W+x0:yy*W+x1]=[color]*(x1-x0)

def _text(p,x,y,text,color=3,scale=2):
    glyph={
      'A':('010','101','111','101','101'),'B':('110','101','110','101','110'),'C':('011','100','100','100','011'),
      'D':('110','101','101','101','110'),'E':('111','100','110','100','111'),'F':('111','100','110','100','100'),
      'G':('011','100','101','101','011'),'H':('101','101','111','101','101'),'I':('111','010','010','010','111'),
      'J':('001','001','001','101','010'),'K':('101','101','110','101','101'),'L':('100','100','100','100','111'),
      'M':('101','111','111','101','101'),'N':('101','111','111','111','101'),'O':('010','101','101','101','010'),
      'P':('110','101','110','100','100'),'Q':('010','101','101','111','011'),'R':('110','101','110','101','101'),
      'S':('011','100','010','001','110'),'T':('111','010','010','010','010'),'U':('101','101','101','101','111'),
      'V':('101','101','101','101','010'),'W':('101','101','111','111','101'),'X':('101','101','010','101','101'),
      'Y':('101','101','010','010','010'),'Z':('111','001','010','100','111'),
      '0':('111','101','101','101','111'),'1':('010','110','010','010','111'),'2':('110','001','010','100','111'),
      '3':('110','001','010','001','110'),'4':('101','101','111','001','001'),'5':('111','100','110','001','110'),
      '6':('011','100','110','101','010'),'7':('111','001','010','010','010'),'8':('010','101','010','101','010'),
      '9':('010','101','011','001','110'),':':('000','010','000','010','000'),'-':('000','000','111','000','000'),' ':('000',)*5}
    cursor=x
    for ch in str(text).upper():
        for yy,row in enumerate(glyph.get(ch,glyph[' '])):
            for xx,v in enumerate(row):
                if v=='1': _rect(p,cursor+xx*scale,y+yy*scale,scale,scale,color)
        cursor+=4*scale

def _frame(queues,phase,step,completed):
    p=[0]*(W*H); _rect(p,0,0,W,H,0)
    _text(p,14,12,'TRAFFIC RL',4,2); _text(p,173,13,f'T {step:03d}',3,1)
    # Intersection roads and dashed lane markings.
    _rect(p,112,52,56,116,1); _rect(p,52,82,176,56,1)
    for y in range(59,79,10): _rect(p,137,y,3,5,2)
    for y in range(145,163,10): _rect(p,137,y,3,5,2)
    for x in range(59,108,12): _rect(p,x,107,6,3,2)
    for x in range(172,222,12): _rect(p,x,107,6,3,2)
    # Approach signal lamps (NS and EW groups).
    _rect(p,119,72,9,9,6 if phase==0 else 5); _rect(p,152,139,9,9,6 if phase==0 else 5)
    _rect(p,99,88,9,9,6 if phase==1 else 5); _rect(p,172,121,9,9,6 if phase==1 else 5)
    # Cars waiting back from the stop line. Each queued car is a small block.
    for i in range(min(queues[0],8)): _rect(p,130,77-i*7,18,5,8)
    for i in range(min(queues[1],8)): _rect(p,132,140+i*7,16,5,13)
    for i in range(min(queues[2],8)): _rect(p,164+i*7,101,5,18,9)
    for i in range(min(queues[3],8)): _rect(p,108-i*7,101,5,18,15)
    _rect(p,18,188,244,1,2); _text(p,20,199,f'NS {queues[0]+queues[1]}  EW {queues[2]+queues[3]}  DONE {completed}',3,1)
    return p

def _gif_lzw(pixels):
    """Simple valid GIF LZW stream using frequent clear codes (small palette)."""
    clear,end=16,17; bits=5; stream=[]
    for px in pixels: stream.extend((clear,int(px)))
    stream.append(end)
    packed=bytearray(); acc=0; nbits=0
    for code in stream:
        acc |= code << nbits; nbits += bits
        while nbits>=8: packed.append(acc&255); acc >>= 8; nbits-=8
    if nbits: packed.append(acc&255)
    return bytes(packed)

def save_rollout_gif(agent, env, path, seed=202, max_frames=60):
    """Run a deterministic trained policy and save its traffic as an animated GIF."""
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    obs,_=env.reset(seed=seed); done=False; frames=[]; stride=max(1,env.config.horizon//max_frames)
    completed=0
    while not done:
        action_result=agent.act(obs,deterministic=True) if hasattr(agent,'model') else agent.act(obs)
        action=action_result[0] if isinstance(action_result,tuple) else action_result
        obs,_,done,_,info=env.step(action); completed=info['throughput']
        if env.step_count%stride==0 or done: frames.append(_frame(env.queues,env.phase,env.step_count,completed))
    with path.open('wb') as f:
        f.write(b'GIF89a'+struct.pack('<HHBBB',W,H,0xF3,0,0))
        for rgb in PALETTE: f.write(bytes(rgb))
        # Infinite looping animation extension.
        f.write(b'!\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00')
        for frame in frames:
            f.write(b'!\xf9\x04\x04'+struct.pack('<H',8)+b'\x00\x00')
            f.write(b','+struct.pack('<HHHHB',0,0,W,H,0)); f.write(b'\x04')
            data=_gif_lzw(frame)
            for start in range(0,len(data),255):
                chunk=data[start:start+255]; f.write(bytes((len(chunk),))); f.write(chunk)
            f.write(b'\x00')
        f.write(b';')
    return len(frames)
