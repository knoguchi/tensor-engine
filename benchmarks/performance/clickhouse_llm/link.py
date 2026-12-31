"""Relink existing ClickHouse objects into a separate stripped benchmark binary."""
import os
from pathlib import Path
import shlex
import subprocess
import sys

root = Path.cwd()
variant = root / sys.argv[1]
build = Path(os.environ["B"])
subprocess.run(["clang-22", "-fPIC", "-O2", "-c", "probe.c", "-I/usr/local/cuda/include",
                "-I"+str(variant/"tensor-engine/include"), "-o", str(variant/"probe.o")],check=True)
with (build / "build.ninja").open() as f:
    line = next(line for line in f if line.startswith("build programs/clickhouse: "))
    objs = line.split("|")[0].split()[3:]
    libs = next(line for line in f if line.startswith("  LINK_LIBRARIES = ")).split(" = ",1)[1]
assert "$" not in libs
old = "contrib/rust-contrib-workspace/strip_rust_symbols/lib_ch_rust_workspace.a"
names = subprocess.check_output(["llvm-nm-22","-g","--defined-only",str(build/old)],text=True)
symbols = [line.split()[-1] for line in names.splitlines() if len(line.split())==3]
rename = root/"rename"
rename.write_text("".join(f"{name} unused_{name}\n" for name in symbols if name.startswith("te_") or name=="rust_eh_personality"))
subprocess.run(["llvm-objcopy-22","--redefine-syms="+str(rename),str(build/old),str(root/"old.a")],check=True)
assert libs.count(old)==1
libs=libs.replace(old,str(root/"old.a"))
args = shlex.split((root/"link").read_text().split(" && ")[1])
assert args[-3:] == ["@CMakeFiles/clickhouse.rsp", "-o", "programs/clickhouse"]
rsp = variant / "args.rsp"
rsp.write_text(" ".join(objs) + " " + str(variant/"probe.o") + " " +
               str(variant/"target/release/libtensor_engine.a") + " " + libs)
subprocess.run(args[:-3]+["-Wl,--strip-all","-Wl,--threads=6","-Wl,--wrap=te_model_execute",
               "-Wl,--wrap=te_model_execute_on_device","@"+str(rsp),"-o",str(variant/"clickhouse")],cwd=build,check=True)
