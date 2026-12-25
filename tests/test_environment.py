import importlib

import pytest

MODULES = [
    "argopy", "captum", "cartopy", "cmocean", "copernicusmarine", "dask", "earthaccess", "fastapi",
    "geoalchemy2", "gsw", "h5netcdf", "lightgbm", "lightning", "mlflow", "netCDF4", "plotly", "psycopg",
    "pyarrow", "shap", "sklearn", "sqlalchemy", "torch", "torch_geometric", "uvicorn", "xarray", "zarr",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


@pytest.mark.gpu
def test_gpu_tensor_and_graph_attention():
    import torch
    from torch_geometric.nn import GATConv

    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")

    x = torch.randn(256, 256)
    on_gpu = (x.cuda() @ x.cuda()).cpu()
    assert torch.allclose(on_gpu, x @ x, rtol=1e-3, atol=1e-3)

    nodes = torch.randn(10, 8, device="cuda")
    edges = torch.randint(0, 10, (2, 30), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        out = GATConv(8, 4, heads=2).cuda()(nodes, edges)
    assert out.shape == (10, 8)
