"""Confere arquivos e recalcula os resultados arquivados, sem executar redes.

Python 3.10 ou posterior; somente biblioteca padrão. Não extrai ZIPs, não
carrega pesos e não altera os pacotes. --baixar obtém apenas os anexos atuais.
Os resultados do teste são lidos dos JSONs numéricos no repositório, sem máscaras.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

RELEASE = "https://github.com/oguel/tcc-umamba/releases/download/resultados-tcc-2026-v1/"
FILES = {
    "01_pesos_e_historicos_100_epocas.zip": "234cb97b21931b4c3b9ec8140003b17ca5319a03cfa899b297140160a6b61a1a",
    "02_continuacao_ate_300_epocas.zip": "22fab13fcdbf7370a659b2c4718f2763e203a9722b4c0121187646ff8e30d11e",
    "06_manifestos_e_conferencia.zip": "73c55a57adefc7acc2be99eb5089aaf98d66e58b295e8589bfc40e09aaf32a40",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def obtain(root: Path, name: str, download: bool) -> Path:
    if name not in FILES:
        raise ValueError(f"Pacote fora do catálogo atual: {name}; nenhum download foi solicitado.")
    target = root / name
    if not target.exists():
        if not download:
            raise ValueError(f"Pacote ausente: {name}. Baixe o anexo da release ou use --baixar.")
        root.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".download")
        # Exclusividade impede sobrescrever um download anterior incompleto.
        with urlopen(RELEASE + name, timeout=120) as source, temporary.open("xb") as dest:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                dest.write(block)
        if digest(temporary) != FILES[name]:
            raise ValueError(f"Integridade divergente: {temporary}. O arquivo foi preservado para inspeção.")
        temporary.rename(target)
    if digest(target) != FILES[name]:
        raise ValueError(f"Integridade divergente: {name}; nenhum resultado será validado.")
    return target


def read_json(archive: ZipFile, name: str):
    entry = archive.getinfo(name)
    if entry.file_size > 16 * 1024 * 1024:
        raise ValueError(f"Registro JSON excessivamente grande: {name}")
    return json.loads(archive.read(entry).decode("utf-8-sig"))


def history(archive: ZipFile, model: str, epochs: int) -> dict:
    candidates = [n for n in archive.namelist() if n.endswith("history.json") and
                  (f"/{model}/" in f"/{n}" or f"_{model}_" in n)]
    if len(candidates) != 1:
        raise ValueError(f"Histórico ambíguo para {model}: {candidates}")
    rows = read_json(archive, candidates[0])
    if [int(r["epoch"]) for r in rows] != list(range(1, epochs + 1)):
        raise ValueError(f"Sequência de épocas incompleta: {model}, {epochs}")
    if not all(math.isfinite(float(r["val_iou"])) for r in rows):
        raise ValueError(f"IoU não finita: {model}")
    best = max(rows, key=lambda row: float(row["val_iou"]))
    return {"epochs": epochs, "best_epoch": int(best["epoch"]), "val_iou": best["val_iou"]}


def metrics(confusion: dict) -> dict:
    tp, fp, tn, fn = (int(confusion[k]) for k in ("tp", "fp", "tn", "fn"))
    if min(tp, fp, tn, fn) < 0:
        raise ValueError("Contagem negativa na matriz de confusão")
    def divide(a, b):
        return a / b if b else 0.0
    return {"iou": divide(tp, tp + fp + fn), "f1": divide(2 * tp, 2 * tp + fp + fn),
            "precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
            "accuracy": divide(tp + tn, tp + fp + tn + fn)}


def test_reports(root: Path | None = None) -> dict:
    """Lê os dois registros numéricos do teste, sem baixar imagens ou máscaras."""
    folder = root or Path(__file__).resolve().parents[1] / "docs/acervo/resultados_teste"
    reports = {}
    manifest = json.loads((folder / "MANIFESTO.json").read_text(encoding="utf-8"))
    for model in ("unet", "umamba"):
        path = folder / f"{model}.json"
        if digest(path) != manifest["sha256"][path.name]:
            raise ValueError(f"Registro numérico divergente: {model}")
        reports[model] = json.loads(path.read_text(encoding="utf-8-sig"))
    return reports


def check(root: Path, download: bool = False) -> dict:
    reports = test_reports()
    paths = {name[:2]: obtain(root, name, download) for name in FILES}
    result = {"scope": "conferencia_de_arquivos_e_aritmetica_sem_nova_inferencia", "models": {}}
    with ZipFile(paths["01"]) as initial, ZipFile(paths["02"]) as extended:
        for model, expected in (("unet", (79, 103)), ("umamba", (87, 275))):
            a, b = history(initial, model, 100), history(extended, model, 300)
            if (a["best_epoch"], b["best_epoch"]) != expected:
                raise ValueError(f"Seleção de melhores épocas divergente: {model}")
            report = reports[model]
            if int(report["checkpoint_epoch"]) != a["best_epoch"] or report["patches"] != 20:
                raise ValueError(f"Protocolo de teste divergente: {model}")
            pooled = {}
            for key in ("primary_patch_pooled", "secondary_unique_scene_pixels"):
                actual = metrics(report[key]["confusion"])
                for name, value in actual.items():
                    if not math.isclose(value, float(report[key]["metrics"][name]), rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError(f"Métrica inconsistente: {model}, {key}, {name}")
                pooled[key] = actual
            result["models"][model] = {"initial": a, "extended": b, "test": pooled}
    with ZipFile(paths["06"]) as manifest:
        assignments = read_json(manifest, "divisao_balanceada_v1.json")["assignments"]
        counts = {k: len(v) for k, v in assignments.items()}
        if counts != {"train": 89, "validation": 20, "test": 20, "purged": 77}:
            raise ValueError(f"Divisão divergente: {counts}")
        all_keys = [key for values in assignments.values() for key in values]
        if len(set(all_keys)) != 206:
            raise ValueError("Identidades repetidas entre conjuntos")
        result["split"] = counts
    result["verified"] = True
    result["does_not_repeat_training_or_inference"] = True
    result["full_training_dataset_included"] = False
    result["test_source"] = "registros_numericos_sem_imagens_ou_mascaras"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pacotes", type=Path, required=True, help="Pasta dos anexos públicos 01, 02 e 06; os JSONs do teste acompanham o código")
    parser.add_argument("--baixar", action="store_true", help="Baixar somente pacotes ausentes; não substitui arquivos existentes")
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.pacotes, args.baixar), ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        print(f"Conferência interrompida: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

