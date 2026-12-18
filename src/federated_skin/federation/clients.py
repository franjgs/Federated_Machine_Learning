"""Simulación de clientes móviles para el experimento federado.

Este módulo define:
- una estructura simple para representar un cliente muestreado,
- un simulador de flota móvil,
- y la lógica de muestreo sin reemplazo dentro de cada ronda.

La idea es que cada ronda federada seleccione varios clientes, y que cada
cliente disponga de un pequeño subconjunto de imágenes del pool global.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Optional

import pandas as pd


class ClientSample:
    """
    Representa un cliente móvil muestreado en una ronda federada.

    Attributes
    ----------
    client_id : int
        Identificador del cliente dentro de la ronda.
    row_indices : List[int]
        Índices de las filas del DataFrame del pool asignadas al cliente.
    """

    def __init__(self, client_id: int, row_indices: List[int], lesion_id: str | None = None) -> None:
        self.client_id = client_id
        self.row_indices = row_indices
        self.lesion_id = lesion_id


class MobileFleetSimulator:
    """
    Simulador de flota de clientes móviles.

    Parameters
    ----------
    df_pool : pd.DataFrame
        DataFrame con las muestras disponibles para los clientes móviles.
        Debe contener al menos la columna 'dx'.
    random_state : int
        Semilla aleatoria para reproducibilidad.
    """

    def __init__(
        self,
        df_pool: pd.DataFrame,
        random_state: int = 42,
    ) -> None:
        self.df_pool = df_pool
        self.random_state = random_state
        self.rng = random.Random(self.random_state)

        self._prepare_pool()

    def _prepare_pool(self) -> None:
        """
        Inicializa el generador aleatorio y construye un índice por clase.
        """
        self.df_pool = self.df_pool.reset_index(drop=True)

        self.class_to_indices: Dict[str, List[int]] = defaultdict(list)
        for idx, row in self.df_pool.iterrows():
            self.class_to_indices[str(row["dx"])].append(idx)

        self.classes = sorted(self.class_to_indices.keys())

    def sample_clients_without_replacement(
        self,
        num_clients: int,
        images_per_client: int,
        class_bias: float = 0.6,
    ) -> List[ClientSample]:
        """
        Muestrea clientes sin reemplazo dentro de una ronda.

        Esto significa que una misma imagen no puede ser asignada a dos
        clientes distintos en la misma ronda.

        El parámetro class_bias introduce heterogeneidad no-IID:
        - valores bajos generan clientes más parecidos entre sí,
        - valores altos generan clientes más sesgados hacia una clase dominante.

        Parameters
        ----------
        num_clients : int
            Número de clientes a simular en la ronda.
        images_per_client : int
            Número de imágenes asignadas a cada cliente.
        class_bias : float
            Probabilidad de elegir una muestra de la clase dominante del cliente.

        Returns
        -------
        List[ClientSample]
            Lista de clientes simulados para la ronda.
        """
        available_global = set(self.df_pool.index.tolist())
        clients: List[ClientSample] = []

        for client_id in range(num_clients):
            if not available_global:
                break

            dominant_class = self.rng.choice(self.classes)
            chosen_indices: List[int] = []

            for _ in range(images_per_client):
                if not available_global:
                    break

                use_dominant = self.rng.random() < class_bias
                candidate_idx: Optional[int] = None

                if use_dominant:
                    dominant_candidates = [
                        idx
                        for idx in self.class_to_indices[dominant_class]
                        if idx in available_global
                    ]
                    if dominant_candidates:
                        candidate_idx = self.rng.choice(dominant_candidates)

                if candidate_idx is None:
                    candidate_idx = self.rng.choice(list(available_global))

                chosen_indices.append(candidate_idx)
                available_global.remove(candidate_idx)

            if chosen_indices:
                clients.append(
                    ClientSample(
                        client_id=client_id,
                        row_indices=chosen_indices,
                    )
                )

        return clients


class PersistentMobileFleetSimulator:
    """Simulate persistent edge nodes, assigning one node to each lesion.

    HAM10000 does not identify patients reliably. The experiment therefore
    uses one lesion as a proxy for one patient/node. Participant selection is
    uniform over node identifiers and never reads diagnosis labels.
    """

    def __init__(self, df_pool: pd.DataFrame, random_state: int = 42) -> None:
        required = {"image_id", "lesion_id"}
        missing = required - set(df_pool.columns)
        if missing:
            raise ValueError(f"Persistent clients require columns: {sorted(missing)}")
        if df_pool["lesion_id"].isna().any():
            raise ValueError("Every persistent client must have a non-null lesion_id.")
        if df_pool["image_id"].astype(str).duplicated().any():
            raise ValueError("The pool contains duplicate image_id values.")
        self.df_pool = df_pool.reset_index(drop=True).copy()
        self.df_pool["image_id"] = self.df_pool["image_id"].astype(str)
        self.df_pool["lesion_id"] = self.df_pool["lesion_id"].astype(str)
        if (self.df_pool["lesion_id"].str.len() == 0).any():
            raise ValueError("Every persistent client must have a non-empty lesion_id.")
        self.random_state = int(random_state)
        self.rng = random.Random(self.random_state)
        self.lesion_to_client_id = {
            lesion_id: client_id
            for client_id, lesion_id in enumerate(sorted(self.df_pool.lesion_id.unique()))
        }
        self.client_to_lesion_id = {client_id: lesion_id for lesion_id, client_id in self.lesion_to_client_id.items()}
        self.lesion_to_row_indices: dict[str, list[int]] = {
            str(lesion_id): group.index.astype(int).tolist()
            for lesion_id, group in self.df_pool.groupby("lesion_id", sort=True)
        }

    @property
    def population_size(self) -> int:
        return len(self.lesion_to_client_id)

    def generate_participation_calendar(self, rounds: int, clients_per_round: int) -> list[dict[str, object]]:
        """Return reproducible round/client/lesion/image assignments.

        Sampling is without replacement within a round, but a node may be
        selected again in later rounds. Each selected node contributes every
        pool image belonging to its lesion.
        """
        if rounds < 1 or clients_per_round < 1:
            raise ValueError("rounds and clients_per_round must be positive.")
        if clients_per_round > self.population_size:
            raise ValueError(
                f"Requested {clients_per_round} clients, but population has {self.population_size} nodes."
            )
        eligible = sorted(self.lesion_to_client_id)
        calendar: list[dict[str, object]] = []
        for round_number in range(1, rounds + 1):
            selected_lesions = self.rng.sample(eligible, clients_per_round)
            for lesion_id in selected_lesions:
                indices = self.lesion_to_row_indices[lesion_id]
                image_ids = self.df_pool.iloc[indices].image_id.astype(str).tolist()
                calendar.append({
                    "round": round_number,
                    "client_id": self.lesion_to_client_id[lesion_id],
                    "lesion_id": lesion_id,
                    "row_indices": indices.copy(),
                    "image_ids": image_ids,
                })
        return calendar

    def save_calendar(self, calendar: list[dict[str, object]], path: str) -> None:
        """Persist the participation calendar as CSV with complete image trace."""
        import json

        rows = [{
            "round": item["round"],
            "client_id": item["client_id"],
            "lesion_id": item["lesion_id"],
            "image_count": len(item["image_ids"]),
            "image_ids": json.dumps(item["image_ids"], ensure_ascii=False),
        } for item in calendar]
        pd.DataFrame(rows, columns=["round", "client_id", "lesion_id", "image_count", "image_ids"]).to_csv(
            path, index=False
        )
