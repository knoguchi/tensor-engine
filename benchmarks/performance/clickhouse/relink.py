"""Link a separate benchmark binary from an existing GPU ClickHouse Ninja build."""
from pathlib import Path
import shlex
import subprocess
import sys

build = Path(sys.argv[1]).resolve()
lib = Path(sys.argv[2]).resolve(strict=True)
binary = Path("clickhouse").resolve()
if binary.exists() or binary.is_symlink():
    raise FileExistsError(binary)
# Use only the compiler invocation, never the post-build symlinks or utilities.
commands = subprocess.check_output(
    ["ninja", "-t", "commands", "programs/clickhouse"], cwd=build, text=True)
cmd = shlex.split(commands.splitlines()[-1].split(" && ")[1])
assert cmd[-3:] == ["@CMakeFiles/clickhouse.rsp", "-o", "programs/clickhouse"]
with (build / "build.ninja").open() as f:
    edge = next(line for line in f if line.startswith("build programs/clickhouse:"))
    objects = edge.split(" | ")[0].split()[3:]
    libs = next(line for line in f if line.startswith("  LINK_LIBRARIES = ")).split(" = ", 1)[1]
assert "$" not in libs and "lib_ch_rust_workspace.a" in libs
# The combined Rust archive contains one stripped.o, including an older
# engine. Rename its C exports on a private copy to avoid interposition.
archive, = [word for word in libs.split() if word.endswith("lib_ch_rust_workspace.a")]
symbols = subprocess.check_output(["llvm-nm-22", "-g", "--defined-only", lib], text=True)
exports = [line.split()[-1] for line in symbols.splitlines() if " T te_" in line]
assert "te_model_execute" in exports and "te_gpu_set_device" in exports
private = Path("workspace.a").resolve()
subprocess.run(["llvm-objcopy-22", *["--redefine-sym=" + s + "=old_" + s for s in exports],
                build / archive, private], check=True)
libs = libs.replace(archive, str(private))
# A static, localized object keeps the two Rust runtimes independent.
subprocess.run(["ld.lld-22", "-r", "--whole-archive", lib, "-o", "engine.o"], check=True)
lib = Path("localized.o").resolve()
subprocess.run(["llvm-objcopy-22", *["--keep-global-symbol=" + s for s in exports],
                "engine.o", lib], check=True)
rsp = Path("link.rsp").resolve()
rsp.write_text(" ".join(objects) + " " + shlex.quote(str(lib)) + " " + libs)
subprocess.run(cmd[:-3] + ["-Wl,--threads=4", "@" + str(rsp), "-o", str(binary)],
               cwd=build, check=True)
