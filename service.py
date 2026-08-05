import bentoml
import pandas as pd
from pydantic import BaseModel

# Load the saved model
model = bentoml.sklearn.load_model("bike_sharing_model:latest")


class BikeSharingInput(BaseModel):
    season: int
    yr: int
    mnth: int
    hr: int
    holiday: int
    weekday: int
    workingday: int
    weathersit: int
    temp: float
    atemp: float
    hum: float
    windspeed: float


@bentoml.service(
    name="bike_sharing_regressor",
)
class BikeSharingService:

    @bentoml.api
    async def predict_json(self, input_data: BikeSharingInput) -> dict:
        input_df = pd.DataFrame([input_data.model_dump()])
        prediction = model.predict(input_df)
        return {
            "predicted_demand": round(float(prediction[0]), 0)
        }

    @bentoml.api
    async def predict_dataframe(self, input_df: pd.DataFrame) -> dict:
        prediction = model.predict(input_df)
        return {
            "predictions": prediction.tolist()
        }