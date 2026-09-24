"""Integration tests against I7N GO-SHIP cast 002 reference data."""

import pytest
import xarray as xr


@pytest.fixture
def ref_nc(require_data):
    """I7N cast 002 LDEO_IX reference NetCDF (skips if not fetched)."""
    return require_data("data/002.nc")


@pytest.mark.integration
def test_reference_netcdf_loads(ref_nc):
    """Reference LDEO_IX output for cast 002 is readable and has data."""
    ds = xr.open_dataset(ref_nc)
    assert len(ds.data_vars) > 0, "NetCDF has no data variables"
    ds.close()


@pytest.mark.integration
def test_reference_netcdf_has_velocity(ref_nc):
    """Reference NetCDF contains at least one velocity variable."""
    ds = xr.open_dataset(ref_nc)
    vel_vars = [
        v
        for v in ds.data_vars
        if any(tok in v.lower() for tok in ("u", "v", "vel", "east", "north"))
    ]
    assert vel_vars, (
        f"No velocity variable found. Variables present: {list(ds.data_vars)}"
    )
    ds.close()


@pytest.mark.integration
def test_reference_cast_depth(ref_nc):
    """Cast 002 reaches approximately 4892 m (within 50 m tolerance)."""
    ds = xr.open_dataset(ref_nc)
    # depth coordinate may be named 'depth', 'z', 'pressure', or similar
    depth_coords = [
        c
        for c in ds.coords
        if any(tok in c.lower() for tok in ("depth", "z", "pressure", "p"))
    ]
    assert depth_coords, f"No depth coordinate found. Coords: {list(ds.coords)}"
    import numpy as np

    max_depth = float(np.nanmax(ds[depth_coords[0]].values))
    assert abs(max_depth - 4892) < 50, (
        f"Expected max depth ~4892 m, got {max_depth:.1f} m"
    )
    ds.close()
