# Loaded through CMAKE_TOOLCHAIN_FILE when `install.sh` builds SupeRansac.
#
# Names the Python of the active environment (Python_EXECUTABLE) for the SupeRansac build.
if(EXISTS "$ENV{CONDA_PREFIX}/bin/python")
    set(Python_EXECUTABLE "$ENV{CONDA_PREFIX}/bin/python" CACHE FILEPATH "Python of the active environment")
endif()
