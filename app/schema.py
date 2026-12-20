from pydantic import BaseModel, ConfigDict, Field, model_validator


class Features(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    credit_limit: float = Field(gt=0, le=1e9)
    current_delinquency: int = Field(ge=1, le=8)
    max_delinquency: int = Field(ge=1, le=8)
    months_in_delinquency: int = Field(ge=1, le=5)
    current_bill_amount: float = Field(ge=-1e9, le=1e9)
    mean_bill_amount: float = Field(ge=-1e9, le=1e9)
    bill_amount_change: float = Field(ge=-1e9, le=1e9)
    last_payment_amount: float = Field(ge=0, le=1e9)
    mean_payment_amount: float = Field(ge=0, le=1e9)
    months_without_payment: int = Field(ge=0, le=5)
    credit_utilization: float = Field(ge=-1e5, le=1e5)
    payment_to_credit_limit: float = Field(ge=0, le=1e5)

    @model_validator(mode="after")
    def consistent(self):
        if self.max_delinquency < self.current_delinquency:
            raise ValueError("max_delinquency below current status")
        return self


COLUMNS = list(Features.model_fields)
