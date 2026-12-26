"""The data layer: downloading, checking and preparing the ocean datasets."""

import os

# On Windows, looking at any variable of a NetCDF file otherwise spends about 0.1 s trying to load
# compression plug-ins. The ones netCDF4 ships do not load there, and no dataset here needs one:
# zlib is built in. "::" is HDF5's way of saying that no plug-in is to be loaded.
if os.name == "nt":
    os.environ.setdefault("HDF5_PLUGIN_PRELOAD", "::")
