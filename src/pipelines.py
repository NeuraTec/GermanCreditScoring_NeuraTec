from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from src.config import RANDOM_STATE

def construir_pipeline(model, preprocessor, use_fs=False, fs_threshold="median", use_sampler=True):
    steps = [("preprocessor", preprocessor)]
    # oversampling solo en train; los *_cw usan class_weight
    if use_sampler:
        steps.append(("sampler", RandomOverSampler(random_state=RANDOM_STATE)))

    if use_fs:
        selector = SelectFromModel(
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
            threshold=fs_threshold
        )
        steps.append(("feature_selection", selector))

    steps.append(("model", model))
    return ImbPipeline(steps)

def mostrar_features_seleccionados(pipeline, X, modelo_nombre, logger, config):
    if "feature_selection" not in pipeline.named_steps:
        logger.info("El mejor pipeline no utiliza selección de características.")
        return
        
    preprocessor = pipeline.named_steps["preprocessor"]
    X_t = preprocessor.transform(X)
    names = preprocessor.get_feature_names_out()
    
    selector = pipeline.named_steps["feature_selection"]
    mask = selector.get_support()
    
   
    importances = selector.estimator_.feature_importances_
    
    selected_names = names[mask]
    selected_importances = importances[mask]
    
    output_dir = config["_project_root"] / config["paths"]["feature_selection"]
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import pandas as pd
    df_features = pd.DataFrame({
        "feature": selected_names,
        "importancia": selected_importances
    }).sort_values(by="importancia", ascending=False)
    
    df_features.to_csv(
        output_dir / f"features_seleccionadas_{modelo_nombre}.csv", index=False
    )
    logger.info("Features seleccionadas y sus importancias guardadas en %s", output_dir)