-- Map rows are already cropped to the common verification domain.
CREATE TABLE movie (mode UInt8, t UInt8, panel UInt8, data Array(Float32)) ENGINE=Memory;
INSERT INTO movie SELECT 0,t,0,observed FROM actual WHERE t<=30;
INSERT INTO movie SELECT 0,t,0,predicted FROM forecast WHERE t>30;
INSERT INTO movie SELECT 1,t,0,predicted FROM forecast;
INSERT INTO movie SELECT 1,t,1,observed FROM actual WHERE t>=30;

-- The palette and time axis are identical for each panel.
CREATE VIEW pixels AS
WITH [0x15283D,0x244C73,0x2378AF,0x31B8D4,0x54D99B,0xE9E66E,
      0xFFAE44,0xF76B40,0xD92C62,0xEF9FFE] AS palette
SELECT mode, t, toUInt16(48 + panel*496 + p%448) AS x, toUInt16(96 + intDiv(p,448)) AS y,
       toUInt32(if(v<0.1 AND ((x-48-panel*496)%100=60 OR (y-96)%100=60),
                   0x243D55,
                   palette[1+(v>=0.1)+(v>=1)+(v>=2)+(v>=5)+(v>=10)
                          +(v>=20)+(v>=30)+(v>=50)+(v>=80)])) AS rgb
FROM movie ARRAY JOIN data AS v, range(143360) AS p
UNION ALL
SELECT mode, t, x, y, rgb FROM file('labels.bin', RowBinary, 'mode UInt8,t UInt8,x UInt16,y UInt16,rgb UInt32') WHERE t!=255
UNION ALL
SELECT mode, toUInt8(frame) AS t, x, y, rgb
FROM (SELECT mode,x,y,rgb FROM file('labels.bin', RowBinary, 'mode UInt8,t UInt8,x UInt16,y UInt16,rgb UInt32') WHERE t=255)
ARRAY JOIN range(mode*30,61) AS frame
UNION ALL
SELECT mode,t, toUInt16(102+intDiv(number,440)*44+number%40) AS x,
       toUInt16(459+intDiv(number%440,40)) AS y, toUInt32(palette[2+intDiv(number,440)]) AS rgb
FROM (SELECT DISTINCT mode,t FROM movie) CROSS JOIN numbers(3960)
UNION ALL
SELECT mode,t,toUInt16(48+number) AS x, toUInt16(60) AS y,
       toUInt32(if(number<=(t-mode*30)*(447+496*mode)/(60-30*mode),
                   if(mode=0 AND number<224,0x51E3C3,0xFFC060),0x29435C)) AS rgb
FROM (SELECT DISTINCT mode,t FROM movie) CROSS JOIN numbers(944) WHERE number<448+496*mode;

-- Fill the margins behind the sparse lettering. Use explicit coordinates.
CREATE VIEW canvas AS
SELECT mode,t,x,y,rgb,0 AS layer FROM
(
    SELECT mode,t,toUInt16(number%(544+496*mode)) AS x,
           toUInt16(intDiv(number,544+496*mode)) AS y,toUInt32(0x0A1422) AS rgb
    FROM (SELECT DISTINCT mode,t FROM movie) CROSS JOIN numbers(530400)
    WHERE number < (544+496*mode)*510
      AND (y<96 OR y>=416 OR x<48 OR (x>=496 AND x<544) OR x>=992)
)
UNION ALL SELECT *,1 AS layer FROM pixels;

CREATE VIEW colors AS
SELECT mode,t,x,y, toUInt8(bitShiftRight(rgb,16)) AS r, toUInt8(bitShiftRight(rgb,8)) AS g,
       toUInt8(rgb) AS b,layer FROM canvas;

SET output_format_image_height=510,output_format_image_streaming_animation=0,
    output_format_image_time_multiplier_seconds=1,output_format_image_time_divisor_seconds=5,
    max_block_size=8192, max_bytes_before_external_sort=240000000;
SELECT x,y,r,g,b,toUInt32(colors.t + if(colors.t>30,3,0)) AS t
FROM colors WHERE mode=0 ORDER BY t,layer
INTO OUTFILE 'history.png' TRUNCATE
SETTINGS output_format_image_width=544 FORMAT PNG;
SELECT x,y,r,g,b,colors.t AS t
FROM colors WHERE mode=1 ORDER BY t,layer
INTO OUTFILE 'compare.png' TRUNCATE
SETTINGS output_format_image_width=1040 FORMAT PNG;
