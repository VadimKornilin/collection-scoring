"""Восстановление и сверка выборки из архива UCI (Yeh, 2009, CC BY 4.0)."""

import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"


def transform(raw):
    rows = raw.loc[raw.PAY_2 >= 1]
    status = rows[[f"PAY_{i}" for i in range(2, 7)]]
    bills = rows[[f"BILL_AMT{i}" for i in range(2, 7)]]
    payments = rows[[f"PAY_AMT{i}" for i in range(2, 7)]]
    return pd.DataFrame(
        {
            "sample_id": rows.ID,
            "credit_limit": rows.LIMIT_BAL,
            "current_delinquency": rows.PAY_2,
            "max_delinquency": status.max(axis=1),
            "months_in_delinquency": status.gt(0).sum(axis=1),
            "current_bill_amount": rows.BILL_AMT2,
            "mean_bill_amount": bills.mean(axis=1),
            "bill_amount_change": rows.BILL_AMT2 - rows.BILL_AMT3,
            "last_payment_amount": rows.PAY_AMT2,
            "mean_payment_amount": payments.mean(axis=1),
            "months_without_payment": payments.eq(0).sum(axis=1),
            "credit_utilization": rows.BILL_AMT2 / rows.LIMIT_BAL,
            "payment_to_credit_limit": rows.PAY_AMT2 / rows.LIMIT_BAL,
            "target": rows.PAY_0.le(0).astype(int),
        }
    )


if __name__ == "__main__":
    with (
        urlopen(URL, timeout=60) as response,
        ZipFile(BytesIO(response.read())) as archive,
    ):
        name = next(n for n in archive.namelist() if n.endswith(".xls"))
        raw = pd.read_excel(BytesIO(archive.read(name)), header=1)
    reference = Path(__file__).with_name("collection_scoring.csv")
    output = Path("state/rebuilt.csv")
    output.parent.mkdir(exist_ok=True)
    transform(raw).to_csv(output, index=False, lineterminator="\r\n")
    pd.testing.assert_frame_equal(
        pd.read_csv(reference), pd.read_csv(output), check_exact=True
    )
    print("Совпадение байтов", reference.read_bytes() == output.read_bytes())
    print(hashlib.sha256(output.read_bytes()).hexdigest())
