import numpy as np

from federated_skin.models.feature_models.linear_model import FederatedLinearModel
from federated_skin.federation.aggregation.factory import build_feature_aggregator


def test_sgd_optimizer_clock_survives_state_roundtrip_and_updates(tmp_path):
    X = np.asarray([[0.0, 0.1], [1.0, 1.1], [0.2, 0.0], [1.2, 0.9]])
    y = np.asarray(["benign", "malignant", "benign", "malignant"])
    model = FederatedLinearModel(random_state=3)
    model.fit_initial(X, y, initial_epochs=2)
    initial_t = float(model.model.t_)

    state = model.get_state()
    restored = FederatedLinearModel(random_state=3)
    restored.set_state(state)
    assert restored.model.t_ == initial_t
    assert restored.model.learning_rate == "optimal"
    assert restored.model.alpha == model.model.alpha
    model_path = tmp_path / "temporary_sgd_model.joblib"
    model.save(model_path)
    loaded = FederatedLinearModel.load(model_path)
    assert loaded.model.t_ == initial_t

    local = restored.client_update(X[:2], y[:2], local_epochs=1)
    assert local["t_"] > initial_t
    assert restored.model.t_ == initial_t  # local work stays on the client copy
    restored.set_state({**restored.get_state(), "t_": local["t_"]})
    assert restored.model.t_ == local["t_"]


def test_sgd_optimal_schedule_decreases_as_t_increases():
    # sklearn's optimal schedule is inversely proportional to alpha * (t + t0).
    alpha, t0 = 1e-4, 1e5
    early_rate = 1.0 / (alpha * (100.0 + t0))
    late_rate = 1.0 / (alpha * (10000.0 + t0))
    assert late_rate < early_rate

    X = np.asarray([[0.0, 0.1], [1.0, 1.1], [0.2, 0.0], [1.2, 0.9]])
    y = np.asarray(["benign", "malignant", "benign", "malignant"])
    base = FederatedLinearModel(random_state=3)
    base.fit_initial(X, y, initial_epochs=1)
    early_state = base.get_state()
    late_state = {**early_state, "t_": early_state["t_"] + 10_000_000}
    early = FederatedLinearModel(random_state=3)
    late = FederatedLinearModel(random_state=3)
    early.set_state(early_state)
    late.set_state(late_state)
    np.random.seed(11)
    early_update = early.client_update(X, y)
    np.random.seed(11)
    late_update = late.client_update(X, y)
    early_delta = np.linalg.norm(early_update["coef_"] - early.model.coef_)
    late_delta = np.linalg.norm(late_update["coef_"] - late.model.coef_)
    assert early_delta > late_delta


def test_initialization_can_reuse_train_only_scaler_across_scenarios():
    X_seed = np.asarray([[0.0, 10.0], [1.0, 12.0], [0.2, 9.0], [1.2, 11.0]])
    y_seed = np.asarray(["benign", "malignant", "benign", "malignant"])
    seed = FederatedLinearModel(random_state=5)
    seed.fit_initial(X_seed, y_seed, initial_epochs=1)

    X_more = np.vstack([X_seed, [[1000.0, -500.0]]])
    y_more = np.append(y_seed, "benign")
    centralized = FederatedLinearModel(random_state=5)
    centralized.fit_initial(X_more, y_more, initial_epochs=1, scaler=seed.scaler)

    np.testing.assert_array_equal(centralized.scaler.mean_, seed.scaler.mean_)
    np.testing.assert_array_equal(centralized.scaler.scale_, seed.scaler.scale_)


def test_federated_aggregation_advances_server_optimizer_clock_by_processed_samples():
    X = np.asarray([[0.0], [1.0], [0.2], [1.2]])
    y = np.asarray(["benign", "malignant", "benign", "malignant"])
    model = FederatedLinearModel(random_state=7)
    model.fit_initial(X, y, initial_epochs=1)
    prior_t = float(model.model.t_)
    states = [
        {"coef_": model.model.coef_.copy(), "intercept_": model.model.intercept_.copy(),
         "n_samples": 2, "optimizer_steps": 2, "t_": prior_t + 2},
        {"coef_": model.model.coef_.copy(), "intercept_": model.model.intercept_.copy(),
         "n_samples": 3, "optimizer_steps": 6, "t_": prior_t + 6},
    ]
    build_feature_aggregator("linear")(model, states, server_lr=0.3)
    assert model.model.t_ == prior_t + 8
