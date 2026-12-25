"""The BIS data portal's download file of a dataset, for when the statistics API is down."""
from __future__ import annotations

import csv
import io
from typing import Collection, Mapping
import zipfile

import requests

BIS_BULK_URL = "https://data.bis.org/static/bulk/{dataset}_csv_col.zip"
_COLUMNS = ("REF_AREA", "COMPILATION", "TIME_PERIOD", "OBS_VALUE")


def fetch_monthly_csv(dataset: str, keep: Mapping[str, Collection[str]], timeout: float) -> str:
    """Monthly observations of the wanted series as the API lays them out: one row per month.

    ``keep`` names the accepted codes by column, such as ``{"REF_AREA": {"TH"}}``.
    """
    resp = requests.get(BIS_BULK_URL.format(dataset=dataset), timeout=timeout)
    resp.raise_for_status()
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(_COLUMNS)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as archive, archive.open(archive.namelist()[0]) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, "utf-8-sig"))
        months = [c for c in reader.fieldnames or () if len(c) == 7 and c[4] == "-"]
        for row in reader:
            if row["FREQ"] != "M" or any(row.get(column) not in codes for column, codes in keep.items()):
                continue
            for month in months:
                if row[month] not in ("", "NaN"):
                    writer.writerow((row["REF_AREA"], row.get("COMPILATION") or "", month, row[month]))
    return out.getvalue()
