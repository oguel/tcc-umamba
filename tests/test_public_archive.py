"""Conferência numérica pública sem a redistribuição de imagens ou máscaras."""

import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "public_archive", ROOT / "scripts/conferir_resultados_publicados.py"
)
assert spec is not None and spec.loader is not None
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


def test_retired_package_never_downloads(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Tentou acessar a rede para um pacote retirado")

    monkeypatch.setattr(archive, "urlopen", unexpected)
    with pytest.raises(ValueError, match="fora do catálogo atual"):
        archive.obtain(tmp_path, "03_teste_espacial_100_epocas.zip", True)


def test_public_numbers_recalculate_original_metrics():
    reports = archive.test_reports()
    for model, epoch in [("unet", 79), ("umamba", 87)]:
        report = reports[model]
        assert report["checkpoint_epoch"] == epoch
        assert report["patches"] == 20
        assert len(report["per_patch"]) == 20
        for group in ("primary_patch_pooled", "secondary_unique_scene_pixels"):
            actual = archive.metrics(report[group]["confusion"])
            expected = {key: report[group]["metrics"][key] for key in actual}
            assert actual == pytest.approx(expected, abs=1e-12)


def test_modified_public_record_is_rejected(tmp_path):
    source = ROOT / "docs/acervo/resultados_teste"
    for p in source.iterdir():
        shutil.copy2(p, tmp_path / p.name)
    (tmp_path / "unet.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Registro numérico divergente"):
        archive.test_reports(tmp_path)


def test_recomposition_requires_data_before_creating_outputs(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "recompose", ROOT / "scripts/reproduzir_materiais_publicos.py"
    )
    assert spec is not None and spec.loader is not None
    recompose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recompose)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="não são redistribuídas"):
        recompose.run(tmp_path / "missing.zip", tmp_path, output)
    assert not output.exists()
