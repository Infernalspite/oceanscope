# CDO and xESMF for regridding. They are Linux tools, so they run in a container.
FROM mambaorg/micromamba:2

RUN micromamba install -y -n base -c conda-forge \
        python=3.12 cdo xesmf esmpy xarray netcdf4 h5netcdf dask numpy scipy pyyaml \
    && micromamba clean -a -y

ENV ESMFMKFILE=/opt/conda/lib/esmf.mk
WORKDIR /work
