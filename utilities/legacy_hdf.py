"""Explicit opt-in for legacy pandas/PyTables experiment data."""

import os


def open_trusted_legacy_hdf(path):
    """Open a legacy store only when the caller has opted into trusted input."""
    if os.environ.get("UBI_SLEEPNET_TRUST_LEGACY_HDF5") != "1":
        raise PermissionError(
            "Legacy pandas HDF5 loading is disabled by default. "
            "See the README before opting in with UBI_SLEEPNET_TRUST_LEGACY_HDF5=1."
        )

    import pandas as pd

    return pd.HDFStore(path, mode="r")
