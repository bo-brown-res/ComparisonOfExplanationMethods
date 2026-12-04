import importlib

from models.AutoModel import AutoModel

MODEL_REGISTRY = {
    'BenchmarkXGBoostClassifier': 'models.BenchmarkXGBoostClassifier',
    'BenchmarkXGBoostRegressor': 'models.BenchmarkXGBoostRegressor',
    'BenchmarkLSTM': 'models.BenchmarkLSTM',
    'BenchmarkGRU': 'models.BenchmarkGRU',
    'BenchmarkTransformer': 'models.BenchmarkTransformer',
    'BenchmarkMiniROCKET': 'models.BenchmarkMiniROCKET',
    'SKLearnLogisticRegressionClassifier': 'models.SKLearnLogisticRegressionClassifier',
    'SKLearnElasticNetRegression': 'models.SKLearnElasticNetRegression',
    'BaseSKLearnModel': 'models.BaseSKLearnModel',
}


def load_specific_model(model_class_name):
    if model_class_name not in MODEL_REGISTRY:
        raise ValueError(f"Model '{model_class_name}' not in MODEL_REGISTRY. Available: {list(MODEL_REGISTRY.keys())}")

    module_path = MODEL_REGISTRY[model_class_name]
    module = importlib.import_module(module_path)
    model_class = getattr(module, model_class_name)
    print(f"INFO - Loaded '{model_class_name}' from '{module_path}'")
    return model_class
