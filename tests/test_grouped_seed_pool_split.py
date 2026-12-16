import pandas as pd
import pytest

from federated_skin.data.splits import make_grouped_seed_pool_split


@pytest.fixture
def grouped_train_frame():
    rows = []
    # Equal-sized lesions and four balanced classes make requested fold sizes
    # attainable to within one lesion while still exercising group isolation.
    for class_index, label in enumerate(("nv", "mel", "bcc", "akiec")):
        for lesion_index in range(30):
            lesion_id = f"{label}-{lesion_index:02d}"
            for image_index in range(10):
                rows.append({
                    "image_id": f"{lesion_id}-{image_index}",
                    "lesion_id": lesion_id,
                    "dx": label,
                })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed_size", [200, 840])
def test_grouped_seed_pool_split_size_coverage_classes_and_disjoint_groups(
    grouped_train_frame, seed_size
):
    seed, pool = make_grouped_seed_pool_split(
        grouped_train_frame, seed_size=seed_size, random_state=17
    )

    # Grouping is mandatory; the target is therefore approximate by up to a
    # lesion's size (10 images here).
    assert abs(len(seed) - seed_size) <= 10
    assert len(seed) + len(pool) == len(grouped_train_frame)
    assert set(seed.image_id) | set(pool.image_id) == set(grouped_train_frame.image_id)
    assert set(seed.image_id).isdisjoint(set(pool.image_id))
    assert set(seed.dx) == set(grouped_train_frame.dx)
    assert set(seed.lesion_id).isdisjoint(set(pool.lesion_id))


def test_grouped_seed_pool_split_is_reproducible(grouped_train_frame):
    first_seed, first_pool = make_grouped_seed_pool_split(
        grouped_train_frame, seed_size=840, random_state=31
    )
    second_seed, second_pool = make_grouped_seed_pool_split(
        grouped_train_frame, seed_size=840, random_state=31
    )

    assert first_seed.image_id.tolist() == second_seed.image_id.tolist()
    assert first_pool.image_id.tolist() == second_pool.image_id.tolist()
