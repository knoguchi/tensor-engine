"""Emit sparse text pixels for ClickHouse. FreeType supplies glyph coverage."""
from pathlib import Path
import struct
import freetype

FONT = Path("/usr/share/fonts/truetype/lato")
faces = {b: freetype.Face(str(FONT / f"Lato-{b}.ttf")) for b in ("Regular","Bold")}
WHITE, DIM, TEAL, GOLD = 0xF2F6FA, 0xA9BDCF, 0x51E3C3, 0xFFC060
BG = 0x0A1422


def text(x, y, string, size=13, color=WHITE, bold=False, right=False):
    face = faces["Bold" if bold else "Regular"]
    face.set_pixel_sizes(0, size)
    if right:
        for c in string:
            face.load_char(c)
            x -= face.glyph.advance.x >> 6
    for c in string:
        face.load_char(c)
        glyph = face.glyph
        bmp = glyph.bitmap
        buf = bmp.buffer
        for j in range(bmp.rows):
            for i in range(bmp.width):
                a = buf[j*bmp.pitch+i]
                if not a:
                    continue
                rgb = sum(round(((color>>k & 255)*a + (BG>>k & 255)*(255-a))/255)<<k for k in (0,8,16))
                px, py = x + glyph.bitmap_left+i, y-glyph.bitmap_top+j
                assert 0 <= px < width and 0 <= py < 510
                out.write(struct.pack("<BBHHI", mode, t, px, py, rgb))
        x += glyph.advance.x >> 6


with open("labels.bin","wb") as out:
    for mode in (0,1):
        width=544+mode*496
        t=255  # Repeated labels
        text(48,29,"Rainfall intensity   /   Arkansas and vicinity",16,WHITE,True)
        text(48,51,"NOAA  MRMS    •    2025.05.01    /    UTC",12,DIM)
        for panel in range(mode+1):
            x = 48 + panel*496
            for v in [33,34,35]:
                text(x-6,100+round((35.6-v)*100),str(v)+"°N",11,DIM,right=True)
            for v in [95,94,93,92]:
                text(x+round((95.6-v)*100)-15,435,str(v)+"°W",11,DIM)
        text(48,472,"mm/h",12,DIM,True)
        for i,label in enumerate(["0.1","1","2","5","10","20","30","50","80+"]):
            text(102+i*44,488,label,11,WHITE)
        if mode:
            text(544,468,"Constant-motion forecast    /    Issued at 01:00 UTC",14,WHITE,True)
            text(544,489,"2-minute intervals    •    0.01° grid    •    Historical case study",12,DIM)
        for t in range(mode*30,61):
            m=t*2
            text(width-48,45,f"{m//60:02}:{m%60:02}",32,WHITE,True,True)
            forecast=t>30
            if mode:
                text(48,82,"FORECAST   /   " + (f"+{m-60:02} min" if forecast else "Initial field"),16,GOLD,True)
                text(544,82,"OBSERVED   /   Radar estimate",16,TEAL,True)
            else:
                text(48,82,"FORECAST   /   From 01:00 UTC" if forecast else "OBSERVED   /   Radar estimate",15,GOLD if forecast else TEAL,True)
                text(width-48,82,f"{m-60:+d} min" if t!=30 else "Forecast origin",15,GOLD if forecast else TEAL,True,True)
