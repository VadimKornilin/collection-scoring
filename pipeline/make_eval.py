import json

from app.schema import COLUMNS
from pipeline.model import EVAL, prepare

test = prepare()[2]
cases = []
for r in test.groupby("target").head(4).to_dict("records"):
    cases.append(
        dict(
            category="ordinary",
            sample_id=r["sample_id"],
            input={k: r[k] for k in COLUMNS},
            expected=r["target"],
        )
    )
x = cases[0]["input"]
for patch in [
    dict(current_bill_amount=-100, credit_utilization=-100 / x["credit_limit"]),
    dict(current_bill_amount=2 * x["credit_limit"], credit_utilization=2),
    dict(last_payment_amount=2 * x["credit_limit"], payment_to_credit_limit=2),
]:
    cases.append(dict(category="boundary", input=x | patch, expected="valid"))
for row in [
    {},
    x | dict(credit_limit=0),
    x | dict(target=1),
    x | dict(last_payment_amount="<script>"),
]:
    cases.append(dict(category="invalid", input=row, expected=422))
EVAL.write_text(
    "".join(json.dumps(dict(id=i, **c)) + "\n" for i, c in enumerate(cases, 1))
)
