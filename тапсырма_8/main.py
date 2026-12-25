import pandas as pd
from features import prepare_features


data = pd.DataFrame({
    "wage": [5.10, 12.50, 7.80, 20.00, 9.40, 6.30, 15.20, 8.00],
    "education": [10, 16, 12, 18, 12, 11, 16, 13],
    "age": [25, 41, 33, 52, 29, 38, 45, 27],
    "gender": ["female", "male", "female", "male", "male", "female", "female", "male"],
    "union": ["no", "yes", "no", "no", "yes", "no", "no", "yes"],
    "occupation": ["worker", "management", "office", "management", "worker", "services", "technical", "worker"],
})

result = prepare_features(data)

text_cols_count = len(result.select_dtypes(exclude="number").columns)
missing_count = int(result.isna().sum().sum())

print("Өлшемі:", result.shape)
print("Мәтіндік бағандар саны:", text_cols_count)
print("Бос мәндер саны:", missing_count)
print("\nДайын кесте:")
print(result.round(3))

assert result.shape == (8, 9), f"Күтілген өлшем (8, 9), шыққаны: {result.shape}"
assert text_cols_count == 0
assert missing_count == 0