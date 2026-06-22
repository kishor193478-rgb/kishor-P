import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
df = pd.read_csv("1_house_rent_data.csv")
X = df[['Area', 'Bedrooms']]
y = df['Rent']
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
model = LinearRegression().fit(Xtr, ytr)
yp = model.predict(Xte)
print("📊 Mean Squared Error:", round(mean_squared_error(yte, yp), 2))
print("📈 R² Score:", round(r2_score(yte, yp), 2))
print("\n🏡 Actual vs Predicted Rent:")
print(pd.DataFrame({'Area': Xte['Area'], 'Bedrooms': Xte['Bedrooms'],
                    'Actual': yte, 'Predicted': yp.round(2)}))
