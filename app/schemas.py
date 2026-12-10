from pydantic import BaseModel, ConfigDict, Field


class PropertyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    MedInc: float = Field(gt=0)
    HouseAge: float = Field(ge=0)
    AveRooms: float = Field(gt=0)
    AveBedrms: float = Field(gt=0)
    Population: float = Field(gt=0)
    AveOccup: float = Field(gt=0)
    Latitude: float = Field(ge=32, le=42.5)
    Longitude: float = Field(ge=-125, le=-114)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[PropertyRecord] = Field(min_length=1, max_length=50)


class Prediction(BaseModel):
    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPrediction(BaseModel):
    predictions: list[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: str
