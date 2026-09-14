V = [f'V{i}' for i in range(1, 29)]


def test_metadata_feature_order(metadata):
    assert metadata['features'] == ['Time'] + V + ['Amount']       # bug #2
    assert metadata['n_features'] == 30
    assert metadata['scaled_features'] == ['Amount', 'Time']


def test_scaler_fitted_on_both_columns(scaler, metadata):           # bug #1
    assert list(scaler.feature_names_in_) == metadata['scaled_features']
    assert scaler.n_features_in_ == 2


def test_booster_matches_metadata(model, metadata):                  # bug #2
    assert list(model.get_booster().feature_names) == metadata['features']
