SET allow_experimental_fixed_array_type = 1, max_threads = 1, max_block_size = 8;

CREATE TABLE frames (t UInt32, rain FixedArray(327680, Float32)) ENGINE = Memory;
INSERT INTO frames SELECT t, rain FROM file('rain.bin', RowBinary, 't UInt32, rain FixedArray(327680, Float32)');

-- The graph has no learned weights. ClickHouse still needs a weights table.
CREATE TABLE no_weights (position UInt32, tensor Array(Float32)) ENGINE = MergeTree ORDER BY position;

-- Compare three consecutive 20-minute intervals. A candidate translates
-- the older rain field to the newer one. Sample every eighth cell.
CREATE TABLE motion ENGINE = Memory AS
WITH
    arrayMap(j -> toUInt32((96 + 4 + intDiv(j, 56)*8)*640 + 96 + 4 + (j%56)*8), range(2240)) AS centers,
    arrayMap(d -> arrayMap(p -> toUInt32(toInt64(p) - (toInt64(d%33)-16)*2
        - (toInt64(intDiv(d,33))-16)*2*640), centers), range(1089)) AS shifted,
    '(graph
       (per_row older Float32)
       (per_row newer Float32)
       (per_row shifted UInt32)
       (per_row centers UInt32)
       (let* ((a (sqrt (gather older shifted 0)))
              (b (sqrt (gather newer centers 0)))
              (delta (add a (mul b -1.0))))
         (output (reduce_sum (mul delta delta) 1))))' AS match_graph
SELECT (toInt32(candidate%33)-16)*2 AS dx,
       (toInt32(intDiv(candidate,33))-16)*2 AS dy,
       sum(loss) AS cost
FROM
(
    SELECT tensorGraphEvaluate(match_graph, 'no_weights', a.rain, b.rain,
           shifted::FixedArray(1089,2240,UInt32), centers::FixedArray(2240,UInt32)).1 AS scores
    FROM frames a INNER JOIN frames b ON a.t + 10 = b.t
    WHERE b.t IN (10,20,30)
)
ARRAY JOIN arrayFlatten(scores) AS loss, range(1089) AS candidate
GROUP BY candidate
ORDER BY cost, dx*dx + dy*dy, candidate LIMIT 1;

SELECT * FROM motion;

-- Advect the 01:00 observation without incorporating any later frame.
-- Each output cell samples the source at the inverse displacement.
CREATE TABLE forecast ENGINE = Memory AS
WITH
    '(graph (per_row x Float32) (per_row i UInt32) (output (gather x i 0)))' AS move_graph
SELECT toUInt32(30 + lead) AS t,
       tensorGraphEvaluate(move_graph, 'no_weights', rain,
          arrayMap(p -> toUInt32((96 + toInt64(intDiv(p,448)) - sy)*640
                                  + 96 + toInt64(p%448) - sx), range(143360))
             ::FixedArray(143360, UInt32)).1 AS predicted
FROM (SELECT rain FROM frames WHERE t=30)
CROSS JOIN
(
    SELECT number AS lead, toInt64(round(dx*number/10.0)) AS sx,
           toInt64(round(dy*number/10.0)) AS sy
    FROM numbers(31) CROSS JOIN motion
);

-- Only now bring in the verification observations.
CREATE TABLE actual ENGINE = Memory AS
SELECT t, tensorGraphEvaluate(
    '(graph (per_row x Float32) (per_row i UInt32) (output (gather x i 0)))',
    'no_weights', rain,
    arrayMap(p -> toUInt32((96 + intDiv(p,448))*640 + 96 + p%448), range(143360))
        ::FixedArray(143360, UInt32)).1 AS observed
FROM frames;

SELECT (f.t-30)*2 AS minutes,
       avg(arrayAvg((x,y) -> abs(x-y), predicted, observed)) AS motion_mae,
       avg(arrayAvg((x,y) -> abs(x-y), baseline, observed)) AS persistence_mae
FROM forecast f INNER JOIN actual a ON f.t=a.t
CROSS JOIN (SELECT observed AS baseline FROM actual WHERE t=30)
GROUP BY f.t ORDER BY minutes;
