"""Test the trust gate without opening any untrusted data."""

import os
import sys
import types
import unittest
from unittest.mock import Mock, patch

from utilities.legacy_hdf import open_trusted_legacy_hdf


class LegacyHdfSafetyTests(unittest.TestCase):
    def test_store_not_opened_without_explicit_opt_in(self):
        backend = types.SimpleNamespace(HDFStore=Mock())
        with patch.dict(sys.modules, {"pandas": backend}):
            for settings in ({}, {"UBI_SLEEPNET_TRUST_LEGACY_HDF5": "0"}):
                with self.subTest(settings=settings), patch.dict(os.environ, settings, clear=True):
                    with self.assertRaises(PermissionError):
                        open_trusted_legacy_hdf("example.h5")
        backend.HDFStore.assert_not_called()

    def test_trusted_mode_preserves_read_only_backend(self):
        backend = types.SimpleNamespace(HDFStore=Mock())
        with patch.dict(sys.modules, {"pandas": backend}), patch.dict(
            os.environ, {"UBI_SLEEPNET_TRUST_LEGACY_HDF5": "1"}, clear=True
        ):
            result = open_trusted_legacy_hdf("verified-local-data.h5")
        backend.HDFStore.assert_called_once_with("verified-local-data.h5", mode="r")
        self.assertIs(result, backend.HDFStore.return_value)
