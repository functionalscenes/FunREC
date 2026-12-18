# Loaded through CMAKE_TOOLCHAIN_FILE when `install.sh` builds SupeRansac (--portable, the default).
#
# Answers the two compiler-flag probes of SupeRansac's CMakeLists.txt, so that -march=native and
# -mtune=native are left out and the library runs on every x86-64 CPU.
set(HAS_march_native OFF CACHE INTERNAL "-march=native is not used")
set(HAS_mtune_native OFF CACHE INTERNAL "-mtune=native is not used")

include("${CMAKE_CURRENT_LIST_DIR}/superansac_python.cmake")
