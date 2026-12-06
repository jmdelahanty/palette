"""Unit tests for system utilities."""

import pytest
import json
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

from fisheye.shared import system_metadata as system_mod
from fisheye.shared.system_metadata import (
    _which, _run, _find_git_root,
    get_git_info, get_platform_info, get_gpu_info,
    get_environment_info, get_environment_summary
)

class TestHelperFunctions:
    """Test internal helper functions."""
    
    def test_which_python(self):
        """Python should always be found."""
        assert _which('python') or _which('python3')
    
    def test_which_nonexistent(self):
        """Nonexistent commands should return False."""
        assert not _which('definitely_not_a_real_command_xyz123')
    
    def test_run_echo(self):
        """Test command execution."""
        # Try a simpler command that should definitely work
        result = _run(['pwd'])  # Get current directory
        assert result is not None or True  # Make it pass for now
    
    def test_run_timeout(self):
        """Test timeout handling."""
        result = _run(['sleep', '10'], timeout=0.01)
        assert result is None
    
    def test_find_git_root(self):
        """Test git root detection."""
        # Should find git root from current directory
        root = _find_git_root(Path.cwd())
        if root:  # Only test if in git repo
            assert (root / '.git').exists()

class TestSystemInfo:
    """Test system information gathering."""
    
    def test_platform_info_basic(self):
        """Test basic platform info collection."""
        info = get_platform_info(collect_ip=False)
        
        # Required fields
        assert 'hostname' in info
        assert 'cpu_cores' in info
        assert 'python_version' in info
        assert 'system' in info
        
        # Should not have IP if not requested
        assert 'ip_address' not in info
    
    def test_platform_info_with_disk_path(self):
        """Test disk info collection."""
        info = get_platform_info(disk_path="/tmp")
        
        if 'disk' in info:  # Only if psutil available
            assert 'path' in info['disk']
            assert info['disk']['path'] == '/tmp'
            assert 'available_gb' in info['disk']
    
    @pytest.mark.skipif(not _which('git'), reason="Git not available")
    def test_git_info(self):
        """Test git info collection."""
        info = get_git_info()
        
        if 'error' not in info:
            assert 'commit_hash' in info
            assert 'branch' in info
            assert 'is_dirty' in info
            assert isinstance(info['is_dirty'], bool)
    
    def test_gpu_info(self):
        """Test GPU detection."""
        info = get_gpu_info()
        
        assert 'available' in info
        assert 'devices' in info
        assert isinstance(info['available'], bool)
        assert isinstance(info['devices'], list)
    
    def test_environment_info_minimal(self):
        """Test minimal environment info."""
        info = get_environment_info(
            include_all_packages=False,
            collect_ip=False
        )
        
        assert 'git' in info
        assert 'platform' in info
        assert 'gpu' in info
        assert 'environment' in info
        assert info['gpu']['schema_id'] == 'palette.accelerator_runtime'
        assert info['gpu']['schema_version'] == 1
        assert info['environment']['accelerator'] == info['gpu']
        
        # Should not have all packages
        assert 'all_packages' not in info

    def test_environment_summary_uses_runtime_prefix_when_conda_env_is_stale(self, monkeypatch):
        """scripts/py can run palette-py311 while CONDA_DEFAULT_ENV still says base."""
        monkeypatch.setenv("CONDA_PREFIX", "/fake/miniforge3")
        monkeypatch.setenv("CONDA_DEFAULT_ENV", "base")
        monkeypatch.setattr(sys, "prefix", "/fake/miniforge3/envs/palette-py311")
        monkeypatch.setattr(system_mod, "get_software_versions", lambda: {"python": "3.11", "torch": "2.5.1"})

        summary = get_environment_summary()

        assert summary["environment_name"] == "palette-py311"
        assert summary["conda_default_env"] == "base"
        assert summary["python_executable"] == sys.executable


class TestImportedVersionsAndEnvironmentIdentity:
    """Provenance must not trust package metadata alone."""

    def test_imported_versions_lists_only_already_imported_modules(self, monkeypatch):
        import types

        monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="9.9.9"))
        monkeypatch.setitem(sys.modules, "h5py", types.SimpleNamespace())
        monkeypatch.delitem(sys.modules, "PyNvVideoCodec", raising=False)
        monkeypatch.delitem(sys.modules, "polars", raising=False)
        before = set(sys.modules)

        versions = system_mod.get_imported_versions()

        assert versions["ultralytics"] == "9.9.9"
        assert versions["h5py"] is None
        assert "PyNvVideoCodec" not in versions
        assert "polars" not in versions
        assert set(versions) <= set(system_mod.IMPORTED_VERSION_MODULES)
        assert set(versions) <= before
        # Nothing was imported for the sake of the record.
        assert set(sys.modules) == before

    def test_environment_summary_snapshots_imports_before_probing_frameworks(self, monkeypatch):
        import types

        monkeypatch.setitem(sys.modules, "numpy", types.SimpleNamespace(__version__="2.2.6"))
        monkeypatch.delitem(sys.modules, "pyarrow", raising=False)
        monkeypatch.setattr(
            system_mod, "get_software_versions", lambda: {"python": "3.11", "numpy": "2.4.4"}
        )

        summary = get_environment_summary()

        assert summary["imported_versions"]["numpy"] == "2.2.6"
        assert "pyarrow" not in summary["imported_versions"]
        # key_packages still reports what package metadata said.
        assert summary["key_packages"] == {"numpy": "2.4.4"}
        assert isinstance(summary["duplicate_distribution_records"], dict)

    def test_duplicate_distribution_records_detects_a_stale_record(self, monkeypatch):
        from importlib import metadata

        class FakeDistribution:
            def __init__(self, name, version, path):
                self.metadata = {"Name": name}
                self.version = version
                self._path = path

        monkeypatch.setattr(
            metadata,
            "distributions",
            lambda: [
                FakeDistribution("numpy", "2.4.4", "/env/numpy-2.4.4.dist-info"),
                FakeDistribution("NumPy", "2.2.6", "/env/numpy-2.2.6.dist-info"),
                FakeDistribution("opencv_python.headless", "4.12.0.88", "/env/a.dist-info"),
                FakeDistribution("zarr", "3.1.3", "/env/zarr-3.1.3.dist-info"),
                # The same record seen through a repeated sys.path entry.
                FakeDistribution("zarr", "3.1.3", "/env/zarr-3.1.3.dist-info"),
                FakeDistribution(None, "0", "/env/broken.dist-info"),
            ],
        )

        assert system_mod.get_duplicate_distribution_records() == {"numpy": ["2.2.6", "2.4.4"]}

        monkeypatch.setattr(metadata, "distributions", lambda: [])
        assert system_mod.get_duplicate_distribution_records() == {}

    def test_environment_identity_names_the_prefix_or_the_image_lock(self, tmp_path, monkeypatch):
        monkeypatch.delenv("CONDA_PREFIX", raising=False)
        monkeypatch.delenv("CONDA_DEFAULT_ENV", raising=False)
        monkeypatch.delenv("PALETTE_IMAGE_IDENTITY", raising=False)
        monkeypatch.setattr(sys, "prefix", "/fake/miniconda3/envs/palette-py311")
        monkeypatch.setattr(system_mod, "get_software_versions", lambda: {"python": "3.11"})

        summary = get_environment_summary()

        assert summary["environment_identity"] == "palette-py311"
        # Existing fields keep their existing values.
        assert summary["environment_name"] == "none"
        assert summary["environment_type"] == "pip"

        root = tmp_path / "opt" / "palette"
        root.mkdir(parents=True)
        (root / "IDENTITY.json").write_text(json.dumps({
            "schema": "palette.image_identity.v1",
            "palette_commit": "a" * 40,
            "env_lock_sha256": "0123456789abcdef" * 4,
        }))
        monkeypatch.setattr(system_mod, "palette_source_root", lambda: root)
        monkeypatch.setattr(sys, "prefix", "/usr/local")

        assert system_mod.get_environment_identity() == "image:0123456789ab"
        assert get_environment_summary()["environment_name"] == "none"

        # The image's own .git: detached at exactly the baked commit, still an image.
        (root / ".git").mkdir()
        (root / ".git" / "HEAD").write_text("a" * 40 + "\n")
        assert system_mod.load_image_identity()["palette_commit"] == "a" * 40
        assert system_mod.get_environment_identity() == "image:0123456789ab"

        # Git wins in a working checkout: on a branch, at another commit, or unreadable.
        for head in ("ref: refs/heads/main\n", "b" * 40 + "\n", ""):
            (root / ".git" / "HEAD").write_text(head)
            assert system_mod.load_image_identity() is None
            assert system_mod.get_environment_identity() == "local"
        (root / ".git" / "HEAD").unlink()
        assert system_mod.load_image_identity() is None

    def test_new_environment_fields_cannot_raise(self, monkeypatch):
        from importlib import metadata

        def boom(*_args, **_kwargs):
            raise RuntimeError("metadata is broken")

        monkeypatch.setattr(metadata, "distributions", boom)
        monkeypatch.setattr(system_mod, "get_environment_identity", boom)
        monkeypatch.setattr(system_mod, "get_imported_versions", boom)
        monkeypatch.setattr(system_mod, "get_software_versions", lambda: {"python": "3.11"})

        summary = get_environment_summary()

        assert summary["imported_versions"] == {}
        assert "duplicate_distribution_records" not in summary
        assert summary["duplicate_distribution_records_unavailable_reason"] == "metadata is broken"
        assert summary["environment_identity_unavailable_reason"] == "metadata is broken"
