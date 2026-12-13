# Importing packages
import pytest
import pandas as pd
from unittest.mock import MagicMock
from sklearn.datasets import make_classification
from src.components.model_trainer import ModelTrainer

# Creating a fixture to give a small synthetic binary classification dataset
@pytest.fixture
def sample_frames():
    train = pd.DataFrame({"f0": [1, 2, 3], "f1": [4, 5, 6], "addicted_label": [0, 1, 0]})
    test  = pd.DataFrame({"f0": [7, 8],    "f1": [9, 10],   "addicted_label": [1, 0]})
    return train, test

# Verifying that the create_feature_target_dataset method works as expected
@pytest.mark.unit
def test_create_feature_target_dataset(tmp_path, sample_frames):
    train, test = sample_frames
    train_path, test_path = tmp_path / "train.parquet", tmp_path / "test.parquet"
    train.to_parquet(train_path, index=False)
    test.to_parquet(test_path, index=False)

    trainer = ModelTrainer()
    trainer.feature_store_config = MagicMock(xform_train_path=str(train_path), xform_test_path=str(test_path))

    X_train, X_test, y_train, y_test = trainer.create_feature_target_dataset()

    assert "addicted_label" not in X_train.columns
    assert "addicted_label" not in X_test.columns
    assert list(X_train.columns) == ["f0", "f1"]
    pd.testing.assert_series_equal(y_train, train["addicted_label"])
    pd.testing.assert_series_equal(y_test, test["addicted_label"])
    assert len(X_train) == 3 and len(X_test) == 2