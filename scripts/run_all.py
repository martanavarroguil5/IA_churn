"""Orquestador del pipeline completo, con ejecucion parcial y limpieza opcional."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.project_paths import (  # noqa: E402
    EDA_ARTIFACTS_DIR,
    EDA_DIR,
    EVALUATION_ARTIFACTS_DIR,
    EVALUATION_DIR,
    FEATURE_ENGINEERING_ARTIFACTS_DIR,
    FEATURE_ENGINEERING_DIR,
    PREDICTION_ARTIFACTS_DIR,
    PREDICTION_DIR,
    PREPROCESSING_ARTIFACTS_DIR,
    PREPROCESSING_DIR,
    STRATEGY_ARTIFACTS_DIR,
    STRATEGY_DIR,
    TRAINING_ARTIFACTS_DIR,
    TRAINING_DIR,
)


@dataclass(frozen=True)
class PipelineStep:
    """Metadatos minimos necesarios para ejecutar una etapa del pipeline."""

    step_id: str
    name: str
    script_path: Path
    outputs_dir: Path


STEPS = [
    PipelineStep(
        step_id="00",
        name="eda",
        script_path=EDA_DIR / "run_eda.py",
        outputs_dir=EDA_ARTIFACTS_DIR,
    ),
    PipelineStep(
        step_id="01",
        name="preprocessing",
        script_path=PREPROCESSING_DIR / "preprocess.py",
        outputs_dir=PREPROCESSING_ARTIFACTS_DIR,
    ),
    PipelineStep(
        step_id="02",
        name="feature_engineering",
        script_path=FEATURE_ENGINEERING_DIR / "feature_engineering.py",
        outputs_dir=FEATURE_ENGINEERING_ARTIFACTS_DIR,
    ),
    PipelineStep(
        step_id="03",
        name="entrenamiento",
        script_path=TRAINING_DIR / "train_models.py",
        outputs_dir=TRAINING_ARTIFACTS_DIR,
    ),
    PipelineStep(
        step_id="04",
        name="evaluacion",
        script_path=EVALUATION_DIR / "evaluate_model.py",
        outputs_dir=EVALUATION_ARTIFACTS_DIR,
    ),
    PipelineStep(
        step_id="05",
        name="prediccion_nuevos",
        script_path=PREDICTION_DIR / "score_new_clients.py",
        outputs_dir=PREDICTION_ARTIFACTS_DIR,
    ),
    PipelineStep(
        step_id="06",
        name="estrategia_comercial",
        script_path=STRATEGY_DIR / "commercial_strategy.py",
        outputs_dir=STRATEGY_ARTIFACTS_DIR,
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el pipeline completo de churn de 00 a 06."
    )
    parser.add_argument(
        "--from-step",
        choices=[step.step_id for step in STEPS],
        default=STEPS[0].step_id,
        help="Primer paso a ejecutar.",
    )
    parser.add_argument(
        "--to-step",
        choices=[step.step_id for step in STEPS],
        default=STEPS[-1].step_id,
        help="Ultimo paso a ejecutar.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Borra los artefactos de los pasos seleccionados antes de ejecutar.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Ruta al interprete de Python a usar.",
    )
    return parser.parse_args()


def selected_steps(from_step: str, to_step: str) -> list[PipelineStep]:
    """Devuelve la ventana cerrada de pasos seleccionada por el usuario."""

    step_ids = [step.step_id for step in STEPS]
    start_idx = step_ids.index(from_step)
    end_idx = step_ids.index(to_step)
    if start_idx > end_idx:
        raise ValueError("--from-step no puede ser posterior a --to-step.")
    return STEPS[start_idx : end_idx + 1]


def clean_outputs(steps: list[PipelineStep]) -> None:
    """Elimina los directorios de salida de los pasos solicitados."""

    for step in steps:
        if step.outputs_dir.exists():
            shutil.rmtree(step.outputs_dir)


def run_step(step: PipelineStep, python_bin: str) -> None:
    print(f"[{step.step_id}] Ejecutando {step.name}: {step.script_path}", flush=True)
    subprocess.run(
        [python_bin, str(step.script_path)],
        cwd=PROJECT_ROOT,
        check=True,
    )
    print(f"[{step.step_id}] OK", flush=True)


def load_json(path: Path) -> dict[str, object] | None:
    """Carga un JSON si existe y devuelve `None` en caso contrario."""

    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def print_summary(last_step_id: str) -> None:
    print("\nResumen final", flush=True)

    if last_step_id >= "00":
        eda = load_json(EDA_ARTIFACTS_DIR / "eda_summary.json")
        if eda is not None:
            print(
                f"- 00 EDA: historico={eda['historical_rows']} filas | "
                f"nuevos={eda['new_clients_rows']} filas | "
                f"columnas_hist={eda['historical_columns']}",
                flush=True,
            )

    if last_step_id >= "03":
        training = load_json(TRAINING_ARTIFACTS_DIR / "training_summary.json")
        if training is not None:
            holdout = training["holdout_metrics"]
            print(
                f"- 03 Entrenamiento: {training['best_model_name']} | "
                f"ROC-AUC={holdout['roc_auc']:.4f} | PR-AUC={holdout['average_precision']:.4f}",
                flush=True,
            )

    if last_step_id >= "04":
        evaluation = load_json(EVALUATION_ARTIFACTS_DIR / "evaluation_summary.json")
        if evaluation is not None:
            threshold = evaluation["recommended_threshold_strategy"]["threshold"]
            holdout = evaluation["recommended_threshold_strategy"]["holdout_metrics"]
            print(
                f"- 04 Evaluacion: threshold={threshold:.2f} | "
                f"precision={holdout['precision']:.4f} | recall={holdout['recall']:.4f}",
                flush=True,
            )

    if last_step_id >= "05":
        prediction = load_json(PREDICTION_ARTIFACTS_DIR / "prediction_summary.json")
        if prediction is not None:
            print(
                f"- 05 Prediccion: clientes={prediction['new_clients_scored']} | "
                f"media_prob={prediction['mean_predicted_churn_probability']:.4f} | "
                f"prioritarios={prediction['clients_above_recommended_threshold']}",
                flush=True,
            )

    if last_step_id >= "06":
        strategy = load_json(STRATEGY_ARTIFACTS_DIR / "strategy_summary.json")
        if strategy is not None:
            print(
                f"- 06 Estrategia: campanas={strategy['campaign_active_clients']} | "
                f"margen_incremental={strategy['expected_incremental_margin_total_eur']:.2f} EUR",
                flush=True,
            )


def main() -> None:
    args = parse_args()
    steps = selected_steps(args.from_step, args.to_step)

    if args.clean:
        clean_outputs(steps)
        print("Artefactos eliminados para los pasos seleccionados.", flush=True)

    for step in steps:
        run_step(step, args.python)

    print_summary(steps[-1].step_id)


if __name__ == "__main__":
    main()
