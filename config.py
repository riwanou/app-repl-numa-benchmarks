import multiprocessing
import os
import re
import subprocess
import tempfile
import datetime

LINUX_COLOR = "Oranges"
CARREFOUR_COLOR = "Greens"
SPARE_COLOR = "Blues"
# Linux Vanilla bars, a soft take on the pressure plot's first touch yellow
VANILLA_COLOR = "#fccd43"

ARCH_SUBNAMES = {
    "IntelR_XeonR_Gold_6130_CPU_@_2.10GHz_X86_64": "gold",
    "IntelR_XeonR_Silver_4216_CPU_@_2.10GHz_X86_64": "silver",
    "INTELR_XEONR_PLATINUM_8568Y+_X86_64": "plat",
    "IntelR_XeonR_Gold_5320_CPU_@_2.20GHz_X86_64": "gold5320",
}

# 6.18 (debugfs) or 7.3 (sysfs and /proc/<pid>/numa_repl)
REPL_DEBUGFS = "/sys/kernel/debug/repl_pt"
REPL_SYSFS = "/sys/kernel/mm/numa_replication"
REPL_PLACEMENTS = ["bound", "first_touch", "interleave", "dynamic"]


def repl_setup(placement: int, exts: list[str]):
    """Main placement and the replicated files, on either kernel."""
    if os.path.isdir(REPL_SYSFS):
        sh(f"echo {REPL_PLACEMENTS[placement]} > {REPL_SYSFS}/main_placement")
        sh(f"echo > {REPL_SYSFS}/files")
        for ext in exts:
            sh(f"echo {ext} > {REPL_SYSFS}/files")
        return
    sh(f"echo {placement} > {REPL_DEBUGFS}/main_placement")
    sh(f"echo 1 > {REPL_DEBUGFS}/clear_registered")
    for ext in exts:
        sh(f"echo {ext} > {REPL_DEBUGFS}/registered")


def repl_write_unreplication(on: bool):
    """Write unreplication, on either kernel."""
    root = REPL_SYSFS if os.path.isdir(REPL_SYSFS) else REPL_DEBUGFS
    sh(f"echo {int(on)} > {root}/write_unreplication")


def repl_knob(name: str, value: int):
    """One 7.3 sysfs knob."""
    sh(f"echo {value} > {REPL_SYSFS}/{name}")


def repl_cmd(cmd: str) -> str:
    """cmd replicated: 7.3 flags the process, its children inherit it."""
    if os.path.isdir(REPL_SYSFS):
        return f"(echo 1 > /proc/self/numa_repl && exec {cmd})"
    return f"""(
      echo 1 > {REPL_DEBUGFS}/policy &&
      {cmd};
      echo 0 > {REPL_DEBUGFS}/policy
    )"""


def get_safe_platform_string():
    arch = os.uname().machine.upper()
    brand_raw = "unknown-cpu"
    try:
        with open("/proc/cpuinfo", "r") as f:
            for line in f:
                if "model name" in line:
                    brand_raw = line.split(":", 1)[1].strip()
                    break
    except Exception as e:
        print(f"Warning: Could not read CPU info from /proc. Error: {e}")

    platform_name = re.sub(
        r"\s+",
        "_",
        re.sub(r"[()]", "", brand_raw).strip(),
    )

    return f"{platform_name}_{arch}"


NUM_THREADS = multiprocessing.cpu_count()
PLATFORM = get_safe_platform_string()

# Anchor every path to the repo, not to the current working directory. The
# benches are launched from just, from run.py, and from subprocesses that
# inherit whatever cwd their caller had, so a bare "results" resolves
# differently depending on who started it, and silently writes (or reads) the
# wrong tree. Deriving from __file__ makes the checkout relocatable: it works
# the same in ~/phd/numa/repl_benches and in /tmp/app-repl-numa-benchmarks.
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

HYDRA_DIR = os.path.join(ROOT_DIR, "..", "linux-hydra-6.5")
HYDRA_NUMACTL = os.path.join(HYDRA_DIR, "hydra-numactl", "numactl")

MITOSIS_DIR = os.path.join(ROOT_DIR, "..", "linux-mitosis-4.17")
MITOSIS_NUMACTL = os.path.join(MITOSIS_DIR, "mitosis-numactl", "numactl")

TMP_DIR = tempfile.gettempdir()
TMP_DIR_ROCKSDB = os.path.join(TMP_DIR, "rocksdb")

# the ann bench's inputs: both are gitignored, so they are per machine
ANN_DATA_DIR = os.path.join(ROOT_DIR, "ann", "data")
ANN_INDEX_DIR = os.path.join(ROOT_DIR, "ann", "indices")

DUCKDB_DATA_DIR = os.path.join(ROOT_DIR, "duckdb_data")
DUCKDB_DB_DIR = os.path.join(DUCKDB_DATA_DIR, "db")
DUCKDB_CB_DIR = os.path.join(DUCKDB_DATA_DIR, "clickbench")

RESULT_DIR = os.path.join(ROOT_DIR, "results")
RESULT_DIR_ANN = os.path.join(RESULT_DIR, PLATFORM, "ann")
RESULT_DIR_LOCALITY = os.path.join(RESULT_DIR, PLATFORM, "locality")
RESULT_DIR_ROCKSDB = os.path.join(RESULT_DIR, PLATFORM, "rocksdb")
RESULT_DIR_FIO = os.path.join(RESULT_DIR, PLATFORM, "fio")
RESULT_DIR_MICROBENCH = os.path.join(RESULT_DIR, PLATFORM, "microbench")
RESULT_DIR_PGTABLE_SYNC = os.path.join(RESULT_DIR_MICROBENCH, "pgtable_sync")
RESULT_DIR_LLAMA = os.path.join(RESULT_DIR, PLATFORM, "llama")
RESULT_DIR_PRESSURE = os.path.join(RESULT_DIR, PLATFORM, "pressure")
RESULT_DIR_SHARING = os.path.join(RESULT_DIR, PLATFORM, "sharing")
RESULT_DIR_DUCKDB = os.path.join(RESULT_DIR, PLATFORM, "duckdb")

PLOT_DIR = os.path.join(ROOT_DIR, "plots")
PLOT_DIR_ANN = os.path.join(PLOT_DIR, "ann")
PLOT_DIR_ROCKSDB = os.path.join(PLOT_DIR, "rocksdb")
PLOT_DIR_FIO = os.path.join(PLOT_DIR, "fio")
PLOT_DIR_LLAMA = os.path.join(PLOT_DIR, "llama")
PLOT_DIR_MONITORING = os.path.join(PLOT_DIR, "monitoring")
PLOT_DIR_PRESSURE = os.path.join(PLOT_DIR, "pressure")
PLOT_DIR_PRESSURE_DETAILS = os.path.join(PLOT_DIR_PRESSURE, "details")
PLOT_DIR_MICROBENCH = os.path.join(PLOT_DIR, "microbench")
PLOT_DIR_PGTABLE_SYNC = os.path.join(PLOT_DIR_MICROBENCH, "pgtable_sync")
PLOT_DIR_SHARING = os.path.join(PLOT_DIR, "sharing")
PLOT_DIR_DUCKDB = os.path.join(PLOT_DIR, "duckdb")

MONITOR_DIR = os.path.join(RESULT_DIR, PLATFORM, "monitor")
MONITOR_PCM = os.path.join(MONITOR_DIR, "pcm")
MONITOR_PCM_MEMORY = os.path.join(MONITOR_DIR, "pcm_memory")
MONITOR_MEM = os.path.join(MONITOR_DIR, "mem")
MONITOR_PERF = os.path.join(MONITOR_DIR, "perf")
# the coherence directory counters, only the sharing bench turns them on
MONITOR_PERF_COHERENCE = os.path.join(MONITOR_DIR, "perf_coherence")


def sh(cmd, cwd=None):
    # default to the repo, not the caller's cwd: these commands run the
    # benches by relative script name ("uv run run_ann.py")
    print(f"$ {cmd}")
    subprocess.run(
        cmd,
        shell=True,
        check=True,
        cwd=cwd or ROOT_DIR,
        executable="/bin/bash",
    )


# legend text, the same sans on every plot
LEGEND_FONT = "DejaVu Sans"


def tune_machine():
    """The provision/run_bench.sh settings, applied by every bench so a run
    does not depend on how it was launched."""
    sh("echo 0 > /proc/sys/kernel/numa_balancing")
    sh("for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > $g; done")
    sh("echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo")
    sh("grep -q '\\[never\\]' /sys/kernel/mm/transparent_hugepage/enabled || echo never > /sys/kernel/mm/transparent_hugepage/enabled")


def get_time():
    return datetime.datetime.now().isoformat()
