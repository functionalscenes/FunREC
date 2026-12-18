"""Compiled Ceres pose-graph optimizers (built by CMake from the C++ sources in this folder)."""
import importlib

part_pgo = importlib.import_module(".part_pgo", __package__)

# What the Python code expects of the compiled module. It is raised together with
# INTERFACE_VERSION in part_pgo/part_pgo.cpp whenever the Python code starts to rely on a
# change of the C++ sources.
PART_PGO_INTERFACE_VERSION = 1
REBUILD_COMMAND = "cmake --build build -j"


def check_part_pgo(module=part_pgo):
    """Raise if the compiled module was built from older C++ sources than this code needs.

    The extension is not rebuilt when the sources change (for example after `git pull`), and
    a stale build fails later with an error that does not name the cause.
    """
    version = getattr(module, "INTERFACE_VERSION", 0)
    if version != PART_PGO_INTERFACE_VERSION:
        raise RuntimeError(
            f"The compiled pose-graph module {getattr(module, '__file__', 'funrec/_ceres/part_pgo')} "
            f"does not match the Python code (interface version {version}, expected "
            f"{PART_PGO_INTERFACE_VERSION}): it was built from other C++ sources. "
            f"Rebuild it from the repository root: {REBUILD_COMMAND}"
        )


__all__ = ["part_pgo", "check_part_pgo", "PART_PGO_INTERFACE_VERSION", "REBUILD_COMMAND"]
