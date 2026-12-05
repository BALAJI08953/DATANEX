"""Traceable, rule-based business interpretation of observed dataset values."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _find_column(df: pd.DataFrame, terms: tuple[str, ...]) -> str | None:
    for column in df.columns:
        name = str(column).strip().lower().replace(" ", "_")
        if any(term in name for term in terms):
            return column
    return None


def _insight(finding: str, evidence: str, implication: str, impact: str,
             action: str, confidence: str, horizon: str) -> dict:
    return {"Finding": finding, "Evidence": evidence, "Business implication": implication,
            "Potential impact": impact, "Recommended action": action,
            "Confidence": confidence, "Time horizon": horizon}


def assess_compatibility(df:pd.DataFrame,industry:str)->dict:
    names={str(c).lower().replace(" ","_"):c for c in df.columns}
    match=lambda terms: next((original for normalized,original in names.items() if any(term in normalized for term in terms)),None)
    date=match(("date","time","timestamp"))
    numeric=list(df.select_dtypes(include="number").columns)
    categorical=list(df.select_dtypes(exclude="number").columns)
    details={"industry":industry,"domain":"General dataset","status":"Limited match","supported":[],"unsupported":[],"missing":[],"next_step":"Review the detected fields and choose an analysis context that matches your data."}
    if industry=="Healthcare":
        ops={"arrival or appointment date":match(("arrival","appointment","admission","discharge","patient_date")),
             "waiting time":match(("wait","waiting_time","triage_time")),
             "bed occupancy":match(("occupied_bed","beds_occupied","occupancy")),
             "bed capacity":match(("bed_capacity","beds_total","capacity")),
             "staff allocation":match(("staff","nurse","doctor")),
             "resource utilization":match(("utilization","resource_use"))}
        insurance={"insurance charges or claim amount":match(("charge","claim_amount","premium","claim_cost")),
                   "policy or claim status":match(("policy","claim_status","claim_type")),
                   "age/demographic information":match(("age","sex","gender","region"))}
        if insurance["insurance charges or claim amount"] and not any(ops[k] for k in ops):
            details.update(domain="Healthcare insurance costs",status="Partial match",supported=[f"Descriptive analysis of {insurance['insurance charges or claim amount']}"]+
                           (["Group comparisons by available demographic fields"] if insurance["age/demographic information"] else []),
                           unsupported=["Hospital arrivals, waiting times, bed occupancy, staffing, and resource utilization"],
                           missing=[k for k,v in ops.items() if not v],
                           next_step="Use Business Insights with the Healthcare insurance costs context for a limited descriptive review. Confirm field definitions and currency; no clinical or hospital operations conclusions will be inferred.")
        elif any(v for v in ops.values()):
            details.update(domain="Hospital operations",status="Compatible",supported=[k for k,v in ops.items() if v],unsupported=[k for k,v in ops.items() if not v],missing=[k for k,v in ops.items() if not v],next_step="Review the supported operational measures and confirm the row grain and date coverage.")
        else:
            details.update(unsupported=["Hospital operations and insurance cost analysis"],missing=["patient/appointment dates, wait times, bed occupancy/capacity, or insurance charges/claims"],next_step="Upload healthcare operational or insurance records with clearly named date, capacity, or cost fields.")
    elif industry=="Retail":
        sales=match(("sales","revenue","amount")); stock=match(("inventory","stock","on_hand")); product=match(("product","sku","item"))
        details.update(domain="Retail transactions" if sales or stock or product else "General dataset",status="Compatible" if sales or stock or product else "Limited match",supported=[label for label,value in (("Sales summaries",sales),("Inventory checks",stock),("Product comparisons",product)) if value],unsupported=[label for label,value in (("Sales summaries",sales),("Inventory checks",stock),("Product comparisons",product)) if not value],missing=[name for name,value in (("sales or revenue",sales),("inventory or stock",stock),("product or SKU",product)) if not value])
    elif industry=="Manufacturing":
        sensors=[c for c in numeric if any(term in str(c).lower() for term in ("sensor","temp","pressure","vibration"))]
        defect=match(("defect","reject","scrap")); production=match(("production","output","units_produced"))
        details.update(domain="Manufacturing process data" if sensors or defect or production else "General dataset",status="Compatible" if sensors or defect or production else "Limited match",supported=(["Sensor distribution checks"] if sensors else [])+(["Defect-label summaries"] if defect else [])+(["Production volume summaries"] if production else []),unsupported=(["Sensor analysis"] if not sensors else [])+(["Defect analysis"] if not defect else [])+(["Production trends"] if not production else []),missing=[name for name,value in (("machine sensor readings",sensors),("defect or scrap labels",defect),("production output",production)) if not value])
    details["rows"]=len(df); details["columns"]=len(df.columns); details["numeric_columns"]=numeric; details["categorical_columns"]=categorical; details["date_column"]=date
    if date:
        parsed=pd.to_datetime(df[date],errors="coerce")
        valid=parsed.dropna()
        details["time_coverage"]=(f"{valid.min().date()} to {valid.max().date()}" if len(valid) else "No parseable date values")
    else: details["time_coverage"]="No date/time column detected"
    details["missing_cells"]=int(df.isna().sum().sum())
    details["duplicate_rows"]=int(df.duplicated().sum()) if len(df) else 0
    return details


def recommendations(df: pd.DataFrame, industry: str) -> list[dict]:
    """Return only observations supported by recognizable columns and computed values."""
    out: list[dict] = []
    if df.empty:
        return out
    dates = _find_column(df, ("date", "time", "timestamp", "day", "month"))

    if industry == "Retail":
        sales = _find_column(df, ("sales", "revenue", "amount", "sales_value", "net_sales"))
        product = _find_column(df, ("product", "item", "sku", "product_name"))
        stock = _find_column(df, ("inventory", "stock", "on_hand", "quantity_available"))
        if sales and pd.api.types.is_numeric_dtype(df[sales]):
            values = pd.to_numeric(df[sales], errors="coerce").dropna()
            if len(values):
                out.append(_insight(
                    f"Recorded {values.sum():,.2f} in total {sales} across {len(values):,} rows.",
                    f"Sum of the uploaded {sales} values; median per row {values.median():,.2f}.",
                    "This describes recorded sales activity in the file and can help prioritize a period or product review.",
                    "Financial impact beyond the recorded total cannot be estimated without confirmed currency, costs, and coverage context.",
                    "Confirm the reporting period, currency, and whether returns or discounts are included before using this total for planning.",
                    "High for the arithmetic in this file; low for business interpretation until scope and units are confirmed.",
                    f"Historical period covered by the dataset; date field detected: {dates or 'none'}.",
                ))
                if product:
                    grouped = df.assign(_sales=pd.to_numeric(df[sales], errors="coerce")).groupby(product, dropna=False)["_sales"].sum(min_count=1).dropna()
                    if len(grouped) >= 2:
                        top = grouped.sort_values(ascending=False).head(1)
                        share = float(top.iloc[0] / grouped.sum() * 100) if grouped.sum() else None
                        out.append(_insight(
                            f"{top.index[0]} has the highest recorded {sales} total.",
                            f"{top.iloc[0]:,.2f} across {int(df[product].eq(top.index[0]).sum()):,} rows" + (f"; {share:.1f}% of grouped sales." if share is not None else "."),
                            "A concentrated sales mix can make availability of leading products operationally important.",
                            "No lost-sales or revenue-at-risk amount is inferred from sales alone.",
                            "Review this product's stock position and replenishment lead time alongside its sales history.",
                            "High for rank within these records; not evidence of future demand.",
                            "Historical dataset period; forecast horizon is not available.",
                        ))
        if stock and pd.api.types.is_numeric_dtype(df[stock]):
            s = pd.to_numeric(df[stock], errors="coerce").dropna()
            if len(s):
                low = int((s <= 0).sum())
                if low:
                    out.append(_insight(
                        f"{low:,} records show zero or negative {stock}.",
                        f"{low:,} of {len(s):,} nonmissing stock values are at or below zero.",
                        "These records may indicate an unavailable item, a timing issue, or a data-entry problem.",
                        "Possible availability exposure; financial value is unknown without product prices and sales velocity.",
                        "Check the affected items against current stock counts and the inventory system of record.",
                        "High for the values present; medium for operational meaning until records are verified.",
                        f"As represented in the uploaded snapshot; date field detected: {dates or 'none'}.",
                    ))

    elif industry == "Healthcare":
        arrival = _find_column(df, ("arrival", "appointment", "registration", "admission", "patient_date")) or dates
        if arrival and not pd.api.types.is_numeric_dtype(df[arrival]):
            parsed = pd.to_datetime(df[arrival], errors="coerce")
            valid = parsed.dropna()
            if len(valid):
                daily = valid.dt.date.value_counts().sort_index()
                out.append(_insight(
                    f"The file contains {len(valid):,} dated operational records across {daily.size:,} dates.",
                    f"Using {arrival}; median {daily.median():.0f} records per observed date, peak {daily.max():,} on {daily.idxmax()}.",
                    "Variation in recorded activity may be useful when reviewing schedules and staffing coverage.",
                    "This does not establish staffing shortages or patient-care effects; only dated records are counted.",
                    "Compare the peak dates with roster and appointment schedules, accounting for missing or duplicate records.",
                    "High for parsed record counts; no clinical interpretation is made.",
                    f"Observed dates from {valid.min().date()} through {valid.max().date()}; this is historical, not a forecast.",
                ))
        occupied = _find_column(df, ("occupied_beds", "beds_occupied", "occupied"))
        capacity = _find_column(df, ("bed_capacity", "available_beds", "beds_total", "capacity"))
        if occupied and capacity:
            occ = pd.to_numeric(df[occupied], errors="coerce")
            cap = pd.to_numeric(df[capacity], errors="coerce").replace(0, np.nan)
            valid = (occ.notna() & cap.notna() & (occ >= 0) & (occ <= cap))
            if valid.any():
                rate = float((occ[valid].sum() / cap[valid].sum()) * 100)
                out.append(_insight(
                    f"Recorded bed occupancy is {rate:.1f}% across rows with valid occupied and capacity values.",
                    f"Computed as total {occupied} divided by total {capacity} for {int(valid.sum()):,} valid rows.",
                    "This can inform an operational review of capacity, subject to the reporting interval and whether rows are snapshots or additive units.",
                    "No staffing or patient outcome is inferred from occupancy alone.",
                    "Confirm the row grain and review high-occupancy periods with the operations team.",
                    "High for the arithmetic; interpretation depends on whether capacities repeat across time.",
                    f"Historical records; date field detected: {dates or 'none'}.",
                ))
        charges=_find_column(df,("charges","claim_amount","premium","claim_cost"))
        if charges and pd.api.types.is_numeric_dtype(df[charges]):
            values=pd.to_numeric(df[charges],errors="coerce").dropna()
            if len(values):
                finding=f"Recorded {charges} values have a median of {values.median():,.2f} and a mean of {values.mean():,.2f}."
                evidence=f"Computed from {len(values):,} nonmissing records; minimum {values.min():,.2f}, maximum {values.max():,.2f}."
                out.append(_insight(finding,evidence,"This is a descriptive summary of insurance costs/charges, not a hospital resource or clinical measure.","No savings, premium adequacy, or claim outcome is inferred from charges alone.","Confirm the currency, reporting period, and whether values are premiums, claims, or billed charges before comparing groups.","High for arithmetic; low for financial interpretation until field definitions are confirmed.",f"Historical records; date field detected: {dates or 'none'}; this is not a forecast."))
                smoker=_find_column(df,("smoker","tobacco"))
                if smoker:
                    grouped=df.assign(_amount=pd.to_numeric(df[charges],errors="coerce")).groupby(smoker)["_amount"].agg(["count","median","mean"]).dropna()
                    if len(grouped)>=2:
                        rows="; ".join(f"{group}: n={int(row['count'])}, median={row['median']:,.2f}" for group,row in grouped.iterrows())
                        out.append(_insight(f"Recorded {charges} differ across {smoker} categories.",rows,"The observed group difference may be useful for descriptive insurance-cost review; it does not establish that the category caused the difference.","No causal or pricing recommendation is made.","Check sample sizes and other factors such as age and BMI before interpreting this comparison.","Moderate for the observed records; not causal and not automatically generalizable.","Historical dataset period; time coverage is unavailable if no valid date column exists."))

    elif industry == "Manufacturing":
        defect = _find_column(df, ("defect", "is_defective", "reject", "scrap"))
        if defect:
            values = df[defect].dropna()
            if len(values):
                if pd.api.types.is_bool_dtype(values) or set(values.astype(str).str.lower().unique()) <= {"true", "false", "yes", "no", "1", "0", "defect", "good", "pass", "fail"}:
                    normalized = values.astype(str).str.lower()
                    positive = normalized.isin({"true", "yes", "1", "defect", "fail"})
                    rate = float(positive.mean() * 100)
                    out.append(_insight(
                        f"{rate:.1f}% of nonmissing {defect} labels are marked as defects or failures.",
                        f"{int(positive.sum()):,} of {len(values):,} labels map to defect/fail under a name-based rule.",
                        "This historical share may help focus a quality-control review.",
                        "It does not identify a cause or prove a process change; label meanings should be confirmed.",
                        "Validate the label mapping and compare the rate by line, product, shift, and time if those fields are available.",
                        "Medium until the dataset's label definitions are confirmed.",
                        f"Historical data; date field detected: {dates or 'none'}.",
                    ))
        sensors = [c for c in df.select_dtypes(include="number").columns if any(x in str(c).lower() for x in ("temp", "pressure", "vibration", "sensor"))]
        machine = _find_column(df, ("machine", "asset", "equipment", "line_id"))
        for col in sensors[:2]:
            s = pd.to_numeric(df[col], errors="coerce")
            q1,q3=s.quantile([.25,.75]); iqr=q3-q1
            if pd.notna(iqr) and iqr>0:
                flagged=(s<q1-1.5*iqr)|(s>q3+1.5*iqr)
                count=int(flagged.sum())
                if count:
                    groups = f" across {df.loc[flagged,machine].nunique(dropna=True)} {machine} values" if machine else ""
                    out.append(_insight(
                        f"{count:,} {col} readings are statistical outlier candidates{groups}.",
                        f"Readings outside 1.5×IQR fences for {col}; this rule flags unusual values, not confirmed faults.",
                        "Unusual readings may warrant a sensor, process, or data-quality check.",
                        "No failure, downtime, or production loss is predicted from this rule.",
                        "Inspect the timestamps, operating state, and maintenance logs for flagged records before taking action.",
                        "Medium as an unusual-value signal; low for causal or maintenance conclusions.",
                        f"Historical observations; date field detected: {dates or 'none'}.",
                    ))
    return out
