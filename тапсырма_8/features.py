import numpy as np
import pandas as pd


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Еңбекақы деректерін модельге дайындайтын өңдеу функциясы (scikit-learn-сіз)."""
    res = df.copy()

    # 1. wage бағанынан log_wage жасау
    res["log_wage"] = np.log(res["wage"])

    # 2. gender пен union бағандарын 0 мен 1-ге айналдыру
    res["gender"] = res["gender"].map({"male": 0, "female": 1}).astype(int)
    res["union"] = res["union"].map({"no": 0, "yes": 1}).astype(int)

    # 3. education пен age бағандарын стандарттап, _z жұрнағымен сақтау
    for col in ["education", "age"]:
        res[f"{col}_z"] = (res[col] - res[col].mean()) / res[col].std()

    # 4. occupation бағанын One-Hot кодтау (drop_first=True)
    occ_dummies = pd.get_dummies(
        res["occupation"],
        prefix="occupation",
        drop_first=True,
        dtype=int,
    )
    res = pd.concat([res, occ_dummies], axis=1)

    # 5. Бастапқы wage, education, age, occupation бағандарын алып тастау
    res = res.drop(columns=["wage", "education", "age", "occupation"])

    return res