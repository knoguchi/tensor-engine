#!/usr/bin/env python3
"""Writes blocks.bin: blocks of the codecs ALP and T64 as ClickHouse stores them.

    generate.py <clickhouse binary> <empty directory>

Each entry is a line "<name> <bytes of the block> <bytes of the values> <FNV-1a 64 of the values>", and then the block.
"""

import pathlib
import subprocess
import sys

binary, directory = sys.argv[1:]
INTEGERS = [f"{sign}Int{bits}" for sign in ("U", "") for bits in (8, 16, 32, 64)]
# The other types of T64, with values on both sides of zero where they have them.
OTHERS = {
    "Date": "toDate(number * 37 % 60000)",
    "DateTime": "toDateTime(number * 7654321 % 4000000000, 'UTC')",
    "DateTime64(3)": "toDateTime64(toInt64(number * 37 % 1001) - 500, 3, 'UTC')",
    "Enum8('a' = -2, 'b' = 3)": "['a', 'b'][number % 2 + 1]",
    "Enum16('a' = -300, 'b' = 300)": "['a', 'b'][number % 2 + 1]",
    "Decimal32(2)": "toDecimal32((toInt64(number * 37 % 1001) - 500) / 4, 2)",
    "Decimal64(2)": "toDecimal64((toInt64(number * 37 % 1001) - 500) * 12345678, 2)",
    "IPv4": "toIPv4(toUInt32(number * 16777259 % 4294967296))",
    "Date32": "toDate32('1970-01-01') + toInt64(number * 37 % 1001) - 500",
    "Time": "toTime(toInt64(number * 37 % 1001) - 500)",
    "Time64(3)": "toTime64(toInt64(number * 37 % 1001) - 500, 3)",
}
VARIANTS = ("byte", "bit", "byte_mask", "bit_mask")


def fnv(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h = (h ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return h


cases = []
for name in INTEGERS:
    bits = int(name.split("Int")[1])
    signed = name[0] == "I"
    values = {
        "small": "number * 7 % 11 + 100",
        "flag": "number % 3 = 0",
        "constant": "42",
        "wide": "sipHash64(number)",
        "multiples": "number * 5 % 13 * 8",
    }
    if signed:
        values |= {
            "cross": "toInt64(number * 7 % 23) - 9",
            "negative": "-20 - toInt64(number * 7 % 11)",
            "cross_multiples": "(toInt64(number * 5 % 13) - 6) * 8",
        }
    if bits >= 16:
        values["twelve"] = "number * 37 % 4001"
    if bits == 64:
        values["forty"] = "sipHash64(number) % 1099511627776"
    for variant in VARIANTS:
        for kind, value in values.items():
            cases.append((f"t64_{variant}_{name}_{kind}", name, f"T64('{variant}')", value, 203))
        cases.append((f"t64_{variant}_{name}_long", name, f"T64('{variant}')", "number * 7 % 3", 9001 if bits == 8 else 1601))
for name, value in OTHERS.items():
    for variant in VARIANTS:
        cases.append((f"t64_{variant}_{name.split('(')[0]}_other", name, f"T64('{variant}')", value, 203))
for name in ("Float32", "Float64"):
    for codec, kind, value, rows in (
        ("ALP(STD)", "decimal", "(number * 37 % 1000) / 100", 2100),
        ("ALP(STD)", "negative", "-toInt64(number * 37 % 1000) / 10", 1024),
        ("ALP(STD)", "constant", "1.5", 1500),
        ("ALP(STD)", "exceptions", "number % 100 = 7 ? sqrt(number) : (number % 50) / 4", 1500),
        ("ALP(STD)", "special", "[0., -0., nan, inf, -inf, 1.25, 3e-39][number % 7 + 1]", 700),
        ("ALP(STD)", "raw", "reinterpretAsFloat64(sipHash64(number))", 1100),
        ("ALP(RD)", "split", "1 + sipHash64(number) / 18446744073709551616", 2100),
        ("ALP(RD)", "split_exceptions", "number % 100 = 7 ? -1e30 * number : 1 + sipHash64(number) / 18446744073709551616", 1500),
        ("ALP(RD)", "raw", "reinterpretAsFloat64(sipHash64(number))", 1100),
    ):
        cases.append((f"alp_{'rd' if 'RD' in codec else 'std'}_{name}_{kind}", name, codec, value, rows))


def run(query):
    result = subprocess.run([binary, "local", "--path", directory], input=query.encode(), capture_output=True)
    if result.returncode:
        sys.exit(result.stderr.decode())
    return result.stdout


settings = "SET enable_t64_codec_mask_variants = 1, allow_experimental_codecs = 1, allow_suspicious_codecs = 1;"
run("CREATE DATABASE d ENGINE = Atomic;" + settings + "".join(
    f"CREATE TABLE d.{case} (v {name} CODEC({codec})) ENGINE = MergeTree ORDER BY () "
    f"SETTINGS min_bytes_for_wide_part = 0, ratio_of_defaults_for_sparse_serialization = 1;"
    f"INSERT INTO d.{case} SELECT CAST({value} AS {name}) FROM numbers({rows}) SETTINGS max_threads = 1;"
    for case, name, codec, value, rows in cases))
paths = dict(line.split("\t") for line in run("SELECT table, path FROM system.parts WHERE active AND database = 'd'").decode().splitlines())

values = run("".join(f"SELECT v FROM d.{case[0]} FORMAT RowBinary;" for case in cases))

with open(pathlib.Path(__file__).parent / "blocks.bin", "wb") as out:
    for case, name, *_ in cases:
        stored = (pathlib.Path(paths[case]) / "v.bin").read_bytes()
        # A checksum of 16 bytes, and then the header: the method byte, and the size of the block and of the values.
        block = stored[16:]
        size, expanded = (int.from_bytes(block[i:i + 4], "little") for i in (1, 5))
        assert size == len(block), f"{case} has more than one block"
        assert block[0] in (0x93, 0x9C), f"{case} has the method {block[0]:#x}"
        out.write(f"{case} {size} {expanded} {fnv(values[:expanded]):016x}\n".encode() + block)
        values = values[expanded:]
assert not values
