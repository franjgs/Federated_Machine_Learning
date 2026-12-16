"""
Funciones auxiliares para preparar los datos del experimento.

Este módulo se encarga de:
- convertir un DataFrame de features en matrices X e y,
- dividir el dataset en:
    1) conjunto inicial de entrenamiento global (seed),
    2) pool de datos para clientes móviles,
    3) conjunto de test independiente.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def df_to_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Convierte un DataFrame de features en una matriz de entrada X
    y un vector de etiquetas y.

    El DataFrame debe contener:
    - una columna 'dx' con la clase,
    - varias columnas de features con prefijo 'f'.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame con las features y la etiqueta de clase.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        X : matriz de características en formato float64
        y : vector de etiquetas en formato string
    """
    feature_cols = [col for col in df.columns if col.startswith("f")]
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["dx"].astype(str).to_numpy()
    return X, y


def make_train_test_split(
    df: pd.DataFrame,
    seed_size: int,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Divide el dataset completo en tres subconjuntos:

    1. df_seed:
       conjunto usado para entrenar el modelo global inicial.

    2. df_pool:
       conjunto de imágenes que no se usan en el entrenamiento inicial
       y que servirán como fuente de datos para los clientes móviles.

    3. df_test:
       conjunto independiente reservado para evaluación.

    La división es estratificada respecto a la clase 'dx'.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset completo con features y etiquetas.
    seed_size : int
        Número de muestras que se usarán para el entrenamiento inicial.
    test_size : float
        Proporción del dataset reservada para test.
    random_state : int
        Semilla aleatoria para reproducibilidad.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        df_seed, df_pool, df_test

    Raises
    ------
    ValueError
        Si no hay suficientes datos para construir las tres particiones.
    """
    if len(df) < seed_size + 50:
        raise ValueError(
            "No hay suficientes imágenes válidas para construir "
            "seed, pool y test."
        )

    # Primera división: separar test del resto
    df_train_pool, df_test = train_test_split(
        df,
        test_size=test_size,
        stratify=df["dx"],
        random_state=random_state,
    )

    if seed_size >= len(df_train_pool):
        raise ValueError(
            "seed_size es demasiado grande respecto al número de muestras "
            "disponibles tras separar el conjunto de test."
        )

    # Segunda división: separar seed inicial del pool federado
    df_seed, df_pool = train_test_split(
        df_train_pool,
        train_size=seed_size,
        stratify=df_train_pool["dx"],
        random_state=random_state,
    )

    return (
        df_seed.reset_index(drop=True),
        df_pool.reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


def make_grouped_train_val_test_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
    group_col: str = "lesion_id",
    label_col: str = "dx",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/validation/test without sharing lesion groups.

    ``validation_size`` is a fraction of the full dataset. HAM10000
    experiments must pass ``lesion_id``; this function deliberately errors
    rather than silently falling back to image-level splitting.
    """
    if group_col not in df:
        raise ValueError(f"Falta {group_col}; no se permite dividir HAM10000 por imagen.")
    if df[group_col].isna().any():
        raise ValueError(f"{group_col} contiene valores vacíos.")
    if not 0 < test_size < 1 or not 0 <= validation_size < 1 or test_size + validation_size >= 1:
        raise ValueError("test_size y validation_size deben sumar menos de 1.")

    def grouped_holdout(frame: pd.DataFrame, fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        n_groups = frame[group_col].nunique()
        n_splits = min(max(2, round(1 / fraction)), n_groups)
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        groups = frame[group_col].astype(str).to_numpy()
        labels = frame[label_col].astype(str).to_numpy()
        overall = pd.Series(labels).value_counts(normalize=True)
        best: tuple[float, np.ndarray, np.ndarray] | None = None
        for keep_idx, hold_idx in splitter.split(frame, labels, groups):
            hold_labels = pd.Series(labels[hold_idx]).value_counts(normalize=True).reindex(overall.index, fill_value=0)
            score = abs(len(hold_idx) / len(frame) - fraction) + float((overall - hold_labels).abs().mean())
            if best is None or score < best[0]:
                best = (score, keep_idx, hold_idx)
        assert best is not None
        return frame.iloc[best[1]].copy(), frame.iloc[best[2]].copy()

    train_validation, test = grouped_holdout(df, test_size, random_state)
    relative_validation = validation_size / (1.0 - test_size)
    train, validation = grouped_holdout(train_validation, relative_validation, random_state + 1) if validation_size else (train_validation, train_validation.iloc[0:0].copy())
    groups = [set(part[group_col].astype(str)) for part in (train, validation, test)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise RuntimeError("Se detectó solapamiento de lesiones entre particiones.")
    return tuple(part.reset_index(drop=True) for part in (train, validation, test))


def make_grouped_seed_pool_split(
    train_df: pd.DataFrame,
    seed_size: int,
    random_state: int = 42,
    group_col: str = "lesion_id",
    label_col: str = "dx",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train into a lesion-disjoint seed and pool.

    ``seed_size`` is a target image count; whole lesion groups are kept
    together, so the achieved count is approximate. Both targets below and
    above half of the training rows are supported.
    """
    if group_col not in train_df or train_df[group_col].isna().any():
        raise ValueError(f"Se requiere {group_col} válido para separar seed y pool.")
    if seed_size <= 0 or seed_size >= len(train_df):
        raise ValueError("seed_size debe estar entre 1 y el número de muestras de train - 1.")
    fraction = seed_size / len(train_df)
    # StratifiedGroupKFold.split() returns (train_indices, held_out_indices).
    # Evaluate several fold counts up to a resolution based on the smaller
    # partition, then combine whole held-out folds into seed candidates.
    smaller_fraction = min(fraction, 1.0 - fraction)
    max_splits = min(max(10, round(1 / smaller_fraction)), train_df[group_col].nunique())
    if max_splits < 2:
        raise ValueError("No hay suficientes lesiones para separar seed y pool.")
    labels = train_df[label_col].astype(str).to_numpy()
    groups = train_df[group_col].astype(str).to_numpy()
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    overall = pd.Series(labels).value_counts(normalize=True)
    for n_splits in range(2, max_splits + 1):
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = [held_out_idx for _, held_out_idx in splitter.split(train_df, labels, groups)]
        folds_for_seed = min(max(1, round(fraction * n_splits)), n_splits - 1)
        for start in range(n_splits):
            selected_folds = [(start + offset) % n_splits for offset in range(folds_for_seed)]
            seed_idx = np.concatenate([folds[index] for index in selected_folds])
            pool_idx = np.setdiff1d(np.arange(len(train_df)), seed_idx, assume_unique=True)
            for seed_candidate, pool_candidate in ((seed_idx, pool_idx), (pool_idx, seed_idx)):
                seed_distribution = pd.Series(labels[seed_candidate]).value_counts(normalize=True).reindex(overall.index, fill_value=0)
                score = abs(len(seed_candidate) - seed_size) / len(train_df) + float((overall - seed_distribution).abs().mean())
                if best is None or score < best[0]:
                    best = (score, seed_candidate, pool_candidate)
    assert best is not None
    seed, pool = train_df.iloc[best[1]].copy(), train_df.iloc[best[2]].copy()
    if set(seed[label_col].astype(str)) != set(train_df[label_col].astype(str)):
        raise ValueError("El seed no contiene todas las clases de train; aumenta seed_size.")
    if set(seed[group_col].astype(str)) & set(pool[group_col].astype(str)):
        raise RuntimeError("Solapamiento de lesiones entre seed y pool.")
    return seed.reset_index(drop=True), pool.reset_index(drop=True)

def ensure_all_dataset_classes_in_seed(
    df_seed: pd.DataFrame,
    df_pool: pd.DataFrame,
    df_test: pd.DataFrame,
    label_col: str = "dx",
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Garantiza que el conjunto seed contenga al menos una muestra de cada clase
    presente en seed, pool y test.

    Si falta alguna clase en df_seed, se mueve una muestra de esa clase desde
    df_pool o, si no existe allí, desde df_test hacia df_seed.

    Parameters
    ----------
    df_seed : pd.DataFrame
        Conjunto seed inicial.
    df_pool : pd.DataFrame
        Conjunto pool inicial.
    df_test : pd.DataFrame
        Conjunto test inicial.
    label_col : str
        Nombre de la columna de clase.
    random_state : int
        Semilla aleatoria para muestreo reproducible.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Seed, pool y test corregidos.
    """
    df_seed_out = df_seed.copy()
    df_pool_out = df_pool.copy()
    df_test_out = df_test.copy()

    seed_classes = set(df_seed_out[label_col].unique())
    all_classes = set(
        pd.concat(
            [
                df_seed_out[label_col],
                df_pool_out[label_col],
                df_test_out[label_col],
            ]
        ).unique()
    )

    missing_classes = sorted(all_classes - seed_classes)

    for class_name in missing_classes:
        pool_candidates = df_pool_out[df_pool_out[label_col] == class_name]

        if not pool_candidates.empty:
            sampled = pool_candidates.sample(n=1, random_state=random_state)
            df_seed_out = pd.concat([df_seed_out, sampled], axis=0)
            df_pool_out = df_pool_out.drop(sampled.index)
            continue

        test_candidates = df_test_out[df_test_out[label_col] == class_name]

        if not test_candidates.empty:
            sampled = test_candidates.sample(n=1, random_state=random_state)
            df_seed_out = pd.concat([df_seed_out, sampled], axis=0)
            df_test_out = df_test_out.drop(sampled.index)

    return (
        df_seed_out.reset_index(drop=True),
        df_pool_out.reset_index(drop=True),
        df_test_out.reset_index(drop=True),
    )
