import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# load dataset
data = pd.read_csv("project_data.csv")

X = data[[
"budget",
"timeline",
"team_size",
"contractor_score",
"complexity",
"location_risk"
]]

y_delay = data["delay"]
y_cost = data["cost_overrun"]

# train models
model_delay = RandomForestRegressor()
model_cost = RandomForestRegressor()

model_delay.fit(X,y_delay)
model_cost.fit(X,y_cost)

# save models
joblib.dump(model_delay,"delay_model.pkl")
joblib.dump(model_cost,"cost_model.pkl")

print("Model trained & saved")