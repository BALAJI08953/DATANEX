"""Deterministic, evidence-grounded answers for the DataNex workspace assistant."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from . import engine
from .domain_knowledge import infer_mappings
from .industry_intelligence import analyze_industry


DOMAIN_GUIDANCE = {
    "Retail": "Retail analysis can compare recorded sales, costs, returns and stock when those fields exist. Revenue is not profit; stock recommendations need current stock and replenishment context.",
    "Healthcare": "Healthcare support here is limited to operational and administrative analysis such as visit volume, waiting time and capacity. It does not provide diagnosis, treatment, triage or care-denial advice.",
    "Manufacturing": "Manufacturing analysis can describe output, defects, downtime and sensor patterns when recorded. Associations can prioritize investigation, but do not prove a machine caused a loss or will fail.",
}

DOMAIN_DEFINITIONS = {
    "Retail": {"gross margin": "Gross margin is sales revenue minus cost of goods sold, divided by sales revenue. It shows the share of revenue left after product cost, before operating expenses, tax and other costs.",
               "inventory turnover": "Inventory turnover compares the cost of goods sold over a period with average inventory value. It is meaningful only when inventory and cost fields cover compatible periods and use compatible units."},
    "Healthcare": {"bed occupancy": "Bed occupancy is the share of available beds occupied during a defined time period. Use staffed and available bed capacity consistently; a high value alone does not establish unsafe care or a need to deny admission.",
                   "patient flow": "Patient flow describes how people move through stages such as arrival, assessment, treatment and discharge. Timestamps and consistent stage definitions help identify operational delays.",
                   "waiting time": "Waiting time is the elapsed time between clearly defined start and end events, such as arrival and first assessment. State the unit and report distributions as well as averages."},
    "Manufacturing": {"machine utilization": "Machine utilization compares time a machine is producing with its planned available production time. Excluded maintenance, setup and idle periods must be defined consistently.",
                       "production yield": "Production yield is the share of input units that become acceptable output. The numerator and denominator need the same batch and inspection scope.",
                       "downtime": "Downtime is recorded time when equipment is unavailable for production. Categories and planned maintenance should be defined before comparing machines.",
                       "predictive maintenance": "Predictive maintenance uses condition and maintenance history to estimate when inspection may be useful. It needs time-stamped sensor readings, failure/maintenance records, and validation against later periods."},
}


def _domain_answer(industry: str, question: str) -> str | None:
    for concept, explanation in DOMAIN_DEFINITIONS.get(industry, {}).items():
        if concept in question:
            return f"**General {industry} guidance**\n{explanation}\n\nThis is domain knowledge, not a conclusion calculated from your dataset."
    return None


def _mapped(df: pd.DataFrame, industry: str) -> dict[str, str | None]:
    suggestions = infer_mappings(df, industry)
    # Use only exact, high-confidence field-name matches. The explanation names every field used.
    return {key: item["column"] if item.get("confidence", 0) >= .95 else None
            for key, item in suggestions.items()}


def _number(df: pd.DataFrame, column: str | None) -> pd.Series | None:
    if not column:
        return None
    return pd.to_numeric(df[column], errors="coerce")


def dataset_context(df: pd.DataFrame | None, industry: str) -> dict[str, Any]:
    if df is None:
        domain_suggestions = {
            "Retail": ["What is gross margin?", "How do retailers manage inventory?", "What is inventory turnover?"],
            "Healthcare": ["What is bed occupancy?", "How is waiting time measured?", "What affects hospital resource utilization?"],
            "Manufacturing": ["What is machine utilization?", "What is production yield?", "What is downtime?"],
        }.get(industry, [])
        return {"suitability": "No dataset selected", "summary": "Select a file to see questions tailored to its fields.",
                "supported": [], "missing": [], "suggestions": domain_suggestions}
    if df.empty or len(df.columns) == 0:
        return {"suitability": "Dataset is empty", "summary": "This file has no records or fields to analyze yet.",
                "supported": [], "missing": ["Upload a file with a header row and data records."], "suggestions": []}
    mappings = _mapped(df, industry)
    columns = {str(column).strip().lower().replace(" ", "_"): column for column in df.columns}
    profile = engine.profile(df)
    fields = ", ".join(f"{column} ({df[column].dtype})" for column in df.columns[:18])
    suggestions: list[str] = []
    supported: list[str] = []
    missing: list[str] = []
    suitability = "Limited industry match"
    if industry == "Retail":
        product = mappings.get("product") or mappings.get("category")
        revenue = mappings.get("revenue") or (mappings.get("selling_price") and mappings.get("quantity"))
        if product and revenue:
            suitability = "Retail sales analysis available"; supported.append("Revenue comparisons")
            suggestions.append("Which products generate the most revenue?")
        if product and revenue and (mappings.get("unit_cost") or mappings.get("cost_of_goods_sold")):
            supported.append("Profit and margin comparisons"); suggestions.append("Which products have the lowest profit margins?")
        else: missing.append("Product cost is required to calculate profit or margin.")
        if mappings.get("stock_on_hand"):
            supported.append("Stock field review")
            if mappings.get("lead_time_days") or mappings.get("reorder_point"): suggestions.append("Which products may need a stock review?")
            else: missing.append("Supplier lead time or a reorder point is needed for replenishment review.")
        if mappings.get("discount_amount") and revenue: suggestions.append("How much discount value is recorded relative to revenue?")
    elif industry == "Healthcare":
        insurance_like = ("charges" in columns and any(term in columns for term in ("smoker", "bmi", "age", "region"))) or any("insurance" in key or "premium" in key for key in columns)
        has_ops = bool(mappings.get("arrival_datetime") or mappings.get("appointment_datetime") or mappings.get("wait_minutes") or mappings.get("occupied_beds"))
        if insurance_like and not has_ops:
            suitability = "Healthcare insurance cost data"; supported.extend(["Insurance charge summaries", "Group comparisons for fields present"])
            charge = columns.get("charges") or columns.get("insurance_charges") or columns.get("premium")
            if charge:
                suggestions.append("How do recorded charges vary by age group?") if "age" in columns else None
                suggestions.append("Which regions have higher average charges?") if "region" in columns else None
                if "age" in columns and "smoker" in columns and "children" in columns:
                    ages = pd.to_numeric(df[columns["age"]], errors="coerce")
                    kids = pd.to_numeric(df[columns["children"]], errors="coerce")
                    no_smoke = df[columns["smoker"]].astype("string").str.strip().str.lower().isin({"no", "non-smoker", "nonsmoker", "never", "false", "0"})
                    if bool(((ages == 20) & (kids == 0) & no_smoke).any()):
                        suggestions.append("What recorded charges are associated with a 20-year-old non-smoker with no children?")
            missing.append("Hospital arrival, waiting-time, and bed-occupancy analysis needs operational records; this file appears to describe insurance costs.")
        elif has_ops:
            suitability = "Healthcare operations data"; supported.append("Operational measures")
            if mappings.get("arrival_datetime") or mappings.get("appointment_datetime"): suggestions.append("When do recorded visits peak?")
            if mappings.get("wait_minutes") and mappings.get("department"): suggestions.append("Which department has the longest average wait?")
            if mappings.get("occupied_beds") and mappings.get("bed_capacity"): suggestions.append("What is the observed bed occupancy?")
        else:
            missing.append("No clear insurance or hospital operations fields were detected.")
    elif industry == "Manufacturing":
        if mappings.get("downtime_minutes") and mappings.get("machine_id"):
            suitability = "Manufacturing operations data"; supported.append("Downtime by machine"); suggestions.append("Which machine has the most downtime?")
        if (mappings.get("defect_count") or mappings.get("rejected_units")) and mappings.get("inspected_units") and (mappings.get("machine_id") or mappings.get("product")):
            suitability = "Manufacturing quality data"; supported.append("Defect share by machine or product"); suggestions.append("Which line has the highest defect share?")
        if mappings.get("production_output"): supported.append("Recorded production output")
        if not supported: missing.append("No confidently named output, defect, or downtime measures were detected.")
    suggestions.append("Why is this dataset’s quality score low?")
    return {"suitability": suitability, "summary": f"{len(df):,} rows · {len(df.columns):,} fields · {profile['missing']:,} missing cells. Fields: {fields}.",
            "supported": supported, "missing": missing, "suggestions": suggestions[:5]}


def _rank(df: pd.DataFrame, group: str | None, value: pd.Series | None, label: str, ascending: bool = False, aggregation: str = "sum") -> str:
    if not group or value is None:
        return "I can’t calculate that from this file because a clearly named grouping field and required numeric measure are missing."
    work = pd.DataFrame({"group": df[group].astype("string"), "value": value}).dropna()
    if work.empty:
        return f"I found {group} and the expected measure, but there are no rows with both values recorded."
    grouped = work.groupby("group")["value"]
    totals = (grouped.mean() if aggregation == "mean" else grouped.sum()).sort_values(ascending=ascending)
    name, amount = totals.index[0], float(totals.iloc[0])
    direction = "lowest" if ascending else "highest"
    return (f"**Direct answer**\n{ name } has the {direction} recorded {label}: **{amount:,.2f}**.\n\n"
            f"**Evidence from your data**\nUsed {group} and {label}; compared {len(totals):,} groups across {len(work):,} complete rows.\n\n"
            "**Business meaning**\nThis is a descriptive total in the source data’s units. It does not explain what caused the result.\n\n"
            "**Recommended action**\nReview the underlying records, time period, and field definitions before changing pricing, assortment, or operations.\n\n"
            "**Limitations**\nThe calculation uses exact high-confidence field-name matches; confirm units, returns, and row grain.")


def answer(df: pd.DataFrame | None, industry: str, question: str,
           history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Answer supported questions using fixed analyses; never executes model-generated code."""
    q = re.sub(r"\s+", " ", question.strip().lower())
    previous = " ".join(item.get("content", "").lower() for item in (history or [])[-4:])
    followup = any(word in q for word in ("their", "those", "them", "that", "what about"))
    if followup and any(word in previous for word in ("product", "products", "sku")):
        q += " products"
    if df is None:
        definition = _domain_answer(industry, q)
        domain_text = definition or f"**About {industry}**\n{DOMAIN_GUIDANCE.get(industry, 'Choose a supported industry to get tailored guidance.')}"
        return {"intent": "general_domain", "source": "industry_knowledge", "answer":
                f"{domain_text}\n\n"
                "**Dataset context**\nNo dataset is selected, so I can’t make claims about your records. Upload or select a dataset for evidence-based analysis."}

    if any(phrase in q for phrase in ("what is ", "define ", "what does ", "how is ")):
        definition = _domain_answer(industry, q)
        if definition:
            return {"intent": "general_domain", "source": "industry_knowledge", "answer": definition}

    if any(word in q for word in ("how many rows", "how many records", "how many columns", "what fields", "which columns", "describe this dataset")):
        profile = engine.profile(df)
        fields = ", ".join(str(column) for column in df.columns[:30]) or "none"
        suffix = f" (first 30 shown of {len(df.columns)})" if len(df.columns) > 30 else ""
        return {"intent": "dataset_profile", "source": "dataset_analysis", "answer": f"**Active dataset**\n**{len(df):,} rows** across **{len(df.columns):,} fields**, with {profile['missing']:,} missing cells and {profile['duplicate_rows']:,} exact duplicate rows.\n\n**Fields**\n{fields}{suffix}.\n\nThese describe the saved source version currently selected in your workspace."}

    if any(word in q for word in ("average", "mean", "median", "correlation", "correlated", "distribution", "statistics")):
        numeric = df.select_dtypes(include="number")
        requested = [column for column in numeric.columns if str(column).lower() in q]
        column = requested[0] if requested else (numeric.columns[0] if len(numeric.columns) == 1 else None)
        if column is not None and numeric[column].notna().any():
            values = numeric[column].dropna()
            return {"intent": "statistical_summary", "source": "dataset_analysis", "answer": f"**{column} summary**\nBased on {len(values):,} recorded numeric values: mean **{values.mean():,.3g}**, median **{values.median():,.3g}**, minimum **{values.min():,.3g}**, maximum **{values.max():,.3g}**.\n\nThese are descriptive statistics in the source field’s units. Check for duplicates, outliers and mixed row meanings before interpreting them."}
        return {"intent": "statistical_summary", "source": "dataset_analysis", "answer": "I can calculate a numeric summary when you name a numeric field. This dataset has " + (", ".join(map(str, numeric.columns[:20])) or "no numeric fields") + "."}

    mapped = _mapped(df, industry)
    if any(word in q for word in ("quality score", "data quality", "quality low", "quality grade")):
        result = engine.quality(df); findings = engine.issues(df)
        top = findings.sort_values("Affected rows", ascending=False).head(5) if len(findings) else findings
        details = "\n".join(f"- {row['Issue']} in **{row['Column']}**: {row['Evidence']}. {row['Suggested action']}" for _, row in top.iterrows()) or "- No configured quality findings were detected."
        return {"intent": "data_quality", "source": "dataset_analysis", "answer":
                f"**Direct answer**\nThe quality heuristic is **{result['overall']}/100**. It is a file-check score, not a probability or business-performance measure.\n\n"
                f"**Evidence from your data**\nCompleteness {result['completeness']}%; uniqueness {result['uniqueness']}%; validity {result['validity']}%; consistency {result['consistency']}%.\n\n{details}\n\n"
                f"**Method and limitations**\n{result['formula']}"}
    if any(word in q for word in ("anomal", "outlier", "unusual record")):
        findings = engine.issues(df); outliers = findings[findings["Issue"].str.contains("outlier", case=False)] if len(findings) else findings
        text = "\n".join(f"- {row['Column']}: {row['Evidence']}" for _, row in outliers.iterrows()) or "No numeric IQR outlier candidates were found by the current rule."
        return {"intent": "anomaly", "source": "dataset_analysis", "answer": f"**Direct answer**\n{ text }\n\nThese are candidates flagged by a 1.5×IQR rule, not confirmed errors. Review the original values and operating context before excluding or correcting records."}
    if any(word in q for word in ("missing", "forecast", "predict", "next month", "next week", "demand")):
        if any(word in q for word in ("forecast", "predict", "next month", "next week", "demand")):
            date_key = "transaction_date" if industry == "Retail" else "arrival_datetime" if industry == "Healthcare" else "production_date"
            date_col = mapped.get(date_key); measure = mapped.get("quantity") if industry == "Retail" else mapped.get("production_output")
            requirement = "dated sales quantity" if industry == "Retail" else "dated visit/appointment records" if industry == "Healthcare" else "dated production output"
            if not date_col or (industry != "Healthcare" and not measure):
                req = requirement + (" and a demand measure" if industry != "Healthcare" else "")
                msg = f"A forecast isn’t available: this dataset needs {req}."
            else:
                parsed = pd.to_datetime(df[date_col], errors="coerce").dropna()
                msg = f"I found {len(parsed):,} valid dates in **{date_col}**, but DataNex does not currently run a validated chronological forecast. I won’t invent a future value."
            return {"intent": "forecasting", "source": "dataset_analysis", "answer": f"**Direct answer**\n{msg}\n\n**Next step**\nAdd or confirm {requirement} with consistent date coverage. A future forecast also needs chronological validation and uncertainty estimates, which are not implemented yet."}
        missing = int(df.isna().sum().sum()); cols = df.isna().sum().sort_values(ascending=False)
        return {"intent": "missing_data", "source": "dataset_analysis", "answer": f"There are **{missing:,} blank cells** across {len(df):,} rows and {len(df.columns):,} fields. Fields with most missing values: " + ", ".join(f"{name} ({int(count):,})" for name, count in cols.head(5).items() if count) + ". Review why values are absent before choosing an imputation method."}
    if industry == "Retail":
        product = mapped.get("product") or mapped.get("category")
        if "why" in q and any(word in q for word in ("declin", "drop", "fall")):
            return {"intent": "business_performance", "source": "dataset_analysis", "answer": "A decline can’t be attributed to a cause from a single overall total. Compare sales by consistent dates and products, then check recorded prices, discounts, returns, stockouts and store coverage. I won’t infer a cause without those comparisons."}
        if "profit" in q or "margin" in q or "losing money" in q:
            rev = _number(df, mapped.get("revenue")); cost = _number(df, mapped.get("cost_of_goods_sold"))
            if rev is None and mapped.get("selling_price") and mapped.get("quantity"):
                rev = _number(df, mapped.get("selling_price")) * _number(df, mapped.get("quantity"))
            if cost is None and mapped.get("unit_cost") and mapped.get("quantity"):
                cost = _number(df, mapped.get("unit_cost")) * _number(df, mapped.get("quantity"))
            if rev is None or cost is None:
                return {"intent": "financial_analysis", "source": "dataset_analysis", "answer": "Profit and margin can’t be calculated reliably because clearly named revenue/selling-price and cost fields are not both available. Add product cost or cost of goods sold, and confirm units and row grain."}
            if "margin" in q:
                work = pd.DataFrame({"group": df[product].astype("string") if product else None, "revenue": rev, "cost": cost}).dropna()
                if product and not work.empty:
                    totals = work.groupby("group")[["revenue", "cost"]].sum()
                    totals = totals[totals["revenue"] != 0]
                    if len(totals):
                        totals["margin"] = (totals["revenue"]-totals["cost"])/totals["revenue"]*100
                        low = any(word in q for word in ("lowest", "low", "losing"))
                        totals = totals.sort_values("margin", ascending=low)
                        name, value = totals.index[0], float(totals.iloc[0]["margin"])
                        return {"intent": "financial_analysis", "source": "dataset_analysis", "answer": f"**Direct answer**\n{ name } has the {'lowest' if low else 'highest'} observed gross margin at **{value:.1f}%**.\n\n**Evidence from your data**\nCalculated as (summed revenue − summed cost) ÷ summed revenue from {len(work):,} rows.\n\n**Business meaning**\nThis is a gross margin comparison in the observed records; it excludes operating expenses, tax and any unrecorded returns.\n\n**Recommended action**\nReview the mapped product cost, discounts and return records for this item before changing prices.\n\n**Limitations**\nConfirm the field units and that the rows represent comparable sales."}
            low = any(word in q for word in ("lowest", "low", "losing"))
            return {"intent": "financial_analysis", "source": "dataset_analysis", "answer": _rank(df, product, rev-cost, "gross profit (revenue minus recorded cost)", ascending=low)}
        if any(word in q for word in ("inventory", "stock", "restock")):
            if not mapped.get("stock_on_hand") or not mapped.get("product") or not (mapped.get("lead_time_days") or mapped.get("reorder_point")):
                return {"intent": "business_performance", "source": "dataset_analysis", "answer": "A responsible restock review needs current stock by product plus supplier lead time or a reorder point, and dated units sold to estimate coverage. Those inputs are not all confidently mapped here, so I can’t recommend reorder quantities."}
            return {"intent": "business_performance", "source": "dataset_analysis", "answer": "This file includes stock and replenishment fields, but I do not yet generate validated reorder quantities in the React assistant. Confirm stock is current, sales are dated, and lead times/reorder points reflect supplier practice before using a replenishment rule."}
        if "revenue" in q or "sales" in q or "product" in q or "category" in q:
            rev = _number(df, mapped.get("revenue"))
            if rev is None and mapped.get("selling_price") and mapped.get("quantity"):
                rev = _number(df, mapped["selling_price"]) * _number(df, mapped["quantity"])
            if rev is not None: return {"intent": "business_performance", "source": "dataset_analysis", "answer": _rank(df, product, rev, "recorded revenue")}
            if "stock" in q or "restock" in q or "inventory" in q:
                return {"intent": "business_performance", "source": "dataset_analysis", "answer": "A restock recommendation needs current stock by product and supplier lead time or a reorder point. Those fields were not confidently identified, so I can’t recommend quantities."}
    if industry == "Healthcare":
        normalized = {str(column).strip().lower().replace(" ", "_"): column for column in df.columns}
        charge_col = next((normalized[key] for key in ("charges", "insurance_charges", "medical_charges", "premium") if key in normalized), None)
        age_match = re.search(r"\bage\s*(?:is|of)?\s*(\d{1,3})\b|\b(\d{1,3})\s*(?:years?[- ]old|y/o)\b", q)
        quote_request = any(phrase in q for phrase in ("insurance amount", "insurance premium", "premium for me", "what will i pay", "how much will i pay", "price for me", "specific price", "estimate my"))
        if charge_col and quote_request and not age_match:
            fields = [label for key, label in (("age", "age"), ("smoker", "smoking status"), ("children", "number of children/dependents")) if key in normalized]
            optional = [label for key, label in (("bmi", "numeric BMI"), ("sex", "sex, if you want a closer cohort comparison"), ("region", "region")) if key in normalized]
            return {"intent": "clarification", "source": "dataset_analysis", "answer": f"I can compare a profile with records in this dataset, but I can’t quote an insurer’s premium. To calculate the closest matching cohort reference, please provide {', '.join(fields)}." + (f" For a narrower comparison, you may also provide {', '.join(optional)}." if optional else "") + " The dataset has no medical-history field, so I won’t ask for medical history. The result will be recorded charges, with the currency and coverage terms subject to confirmation."}
        if charge_col and age_match and ("insurance" in q or "charge" in q or "cost" in q or "amount" in q):
            age = int(age_match.group(1) or age_match.group(2))
            smoker_col = normalized.get("smoker")
            children_col = normalized.get("children") or normalized.get("dependents")
            if smoker_col and children_col and ("no smoking" in q or "non-smok" in q or "non smok" in q or "not smok" in q or "doesn’t smoke" in q or "doesn't smoke" in q):
                child_match = re.search(r"\b(\d+)\s+(?:children|dependents?)\b", q)
                children = 0 if "no children" in q or "no dependents" in q or "without children" in q else int(child_match.group(1)) if child_match else None
                if children is not None:
                    smoking = df[smoker_col].astype("string").str.strip().str.lower()
                    no_smoke = smoking.isin({"no", "non-smoker", "nonsmoker", "never", "false", "0"})
                    ages = pd.to_numeric(df[normalized.get("age", "age")], errors="coerce") if "age" in normalized else None
                    dependent_values = pd.to_numeric(df[children_col], errors="coerce")
                    charges = pd.to_numeric(df[charge_col], errors="coerce")
                    if ages is not None:
                        cohort = charges[(ages == age) & no_smoke & (dependent_values == children)].dropna()
                        if len(cohort):
                            bmi_note = "The word ‘slim’ was not converted into a guessed BMI." if "slim" in q else "BMI was not supplied."
                            return {"intent": "dataset_cohort_summary", "source": "dataset_analysis", "answer": f"**Dataset reference for age {age}, non-smoker, {children} children**\nThe closest matching cohort has a median recorded **{charge_col}** of **{cohort.median():,.2f}**. The middle half ranges from **{cohort.quantile(.25):,.2f}** to **{cohort.quantile(.75):,.2f}**, across {len(cohort)} matching records.\n\n**What this means**\nThis is a historical data reference for the profile details provided, not an insurer quote. The file does not specify currency. {bmi_note} Sex and region vary across this cohort, so this is not a single-person price. The dataset has no medical-history field, and no medical history is needed for this comparison. A real premium depends on insurer, coverage, location, and underwriting terms."}
                        return {"intent": "unsupported_analysis", "source": "dataset_analysis", "answer": f"I couldn’t find matching records for age {age}, non-smoker, and {children} children in this dataset. I can’t estimate a cohort amount from the available rows. Also, recorded {charge_col} is not necessarily an insurance premium."}
        group_col = None
        group_kind = "category"
        if charge_col and ("age group" in q or "age band" in q) and "age" in normalized:
            group_col = normalized["age"]; group_kind = "age"
        elif charge_col and ("smok" in q or "tobacco" in q) and "smoker" in normalized:
            group_col = normalized["smoker"]
        elif charge_col and "region" in q and "region" in normalized:
            group_col = normalized["region"]
        if charge_col and group_col:
            amounts = pd.to_numeric(df[charge_col], errors="coerce")
            if group_kind == "age":
                age = pd.to_numeric(df[group_col], errors="coerce")
                groups = pd.cut(age, bins=[0, 18, 30, 45, 60, float("inf")], labels=["under 18", "18–29", "30–44", "45–59", "60+"])
            else:
                groups = df[group_col].astype("string").str.strip()
            grouped = pd.DataFrame({"group": groups, "amount": amounts}).dropna().groupby("group", observed=False)["amount"].agg(["mean", "count"]).sort_values("mean", ascending=False)
            grouped = grouped[grouped["count"] > 0]
            if len(grouped):
                top = grouped.iloc[0]
                return {"intent": "business_performance", "source": "dataset_analysis", "answer": f"**Direct answer**\n{grouped.index[0]} has the highest average recorded charges: **{top['mean']:,.2f}**.\n\n**Evidence from your data**\nCompared {group_col} with {charge_col} across {int(grouped['count'].sum()):,} rows with both values.\n\n**Business meaning**\nThis is an association in the uploaded insurance-cost records, not evidence that the grouping factor caused the difference.\n\n**Recommended action**\nCheck coverage, sample size and other differences between groups before interpreting costs.\n\n**Limitations**\nThe file’s healthcare label does not make these hospital operations data; charge units and insurance definitions should be confirmed."}
        dept = mapped.get("department")
        wait = _number(df, mapped.get("wait_minutes"))
        if "wait" in q and wait is not None and dept:
            return {"intent": "business_performance", "source": "dataset_analysis", "answer": _rank(df, dept, wait, "average recorded wait", ascending=False, aggregation="mean")}
        date_col = mapped.get("arrival_datetime") or mapped.get("appointment_datetime")
        if any(word in q for word in ("peak", "busiest", "arrivals", "demand")) and date_col:
            dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
            if len(dates):
                periods = dates.dt.day_name().value_counts()
                return {"intent": "business_performance", "source": "dataset_analysis", "answer": f"**Direct answer**\n{periods.index[0]} has the most recorded visits ({int(periods.iloc[0]):,}) by weekday.\n\n**Evidence**\nCounted {len(dates):,} valid dates in **{date_col}**. This describes the uploaded records, not unique patients or future demand.\n\n**Recommended action**\nCompare the pattern with clinic hours, appointment availability and staffing rosters. Do not use it to delay or deny care."}
    if industry == "Manufacturing":
        group = mapped.get("machine_id")
        if "downtime" in q:
            return {"intent": "business_performance", "source": "dataset_analysis", "answer": _rank(df, group, _number(df, mapped.get("downtime_minutes")), "recorded downtime")}
        if "defect" in q or "reject" in q or "production line" in q:
            bad = _number(df, mapped.get("defect_count") or mapped.get("rejected_units")); inspected = _number(df, mapped.get("inspected_units"))
            group_column = group or mapped.get("product")
            if bad is not None and inspected is not None and group_column:
                compare = pd.DataFrame({"group": df[group_column].astype("string"), "bad": bad, "inspected": inspected}).dropna()
                totals = compare.groupby("group")[["bad", "inspected"]].sum()
                totals = totals[totals["inspected"] > 0]
                if len(totals):
                    totals["rate"] = totals["bad"] / totals["inspected"]
                    name = totals["rate"].idxmax()
                    return {"intent": "business_performance", "source": "dataset_analysis", "answer": f"**Direct answer**\n{name} has the highest observed defect share at {totals.loc[name, 'rate']*100:.2f}% ({totals.loc[name, 'bad']:,.0f} defects of {totals.loc[name, 'inspected']:,.0f} inspected units).\n\nThis is a descriptive association, not proof that the line caused defects. Compare product mix, batch, and inspection practice before changing process settings."}
            return {"intent": "business_performance", "source": "dataset_analysis", "answer": _rank(df, group_column, bad, "recorded defects")}
        if "maintenance" in q or "failure" in q:
            return {"intent": "recommendation", "source": "domain_and_dataset", "answer": "Predictive maintenance needs time-stamped machine condition data, maintenance/failure history, and enough labeled events to validate warning performance. Sensor anomalies can support investigation but cannot establish failure. Review available downtime, vibration, temperature and maintenance records with engineering staff."}

    if any(word in q for word in ("recommend", "what should i", "what should we", "investigate", "opportunity", "insight", "business performance")):
        result = analyze_industry(df, industry)
        kpis = "\n".join(f"- **{item['label']}: {item['value']}** — {item['help']}" for item in result["kpis"][:5]) or "- No industry KPIs were calculated from confidently matched fields."
        insights = "\n".join(f"- {item['Finding']} Evidence: {item['Evidence']} Suggested action: {item['Recommended action']} Limits: {item['Confidence and limitations']}" for item in result["insights"][:3]) or "- No supported industry-specific findings were generated."
        missing = "\n".join(f"- {item['analysis']} needs {item['needs']}" for item in result["missing"][:5]) or "- No major required input was flagged by the supported analyses."
        return {"intent": "recommendation", "source": "industry_analysis", "answer": f"**Observed measures**\n{kpis}\n\n**Findings to investigate**\n{insights}\n\n**Information still needed**\n{missing}\n\nThese are historical, rule-based descriptions. Confirm the suggested field meanings, units, and record grain before acting."}

    if any(word in q for word in ("clean", "improve", "fix my data")):
        return {"intent": "data_cleaning", "source": "dataset_analysis", "answer": f"This dataset has {int(df.isna().sum().sum()):,} missing cells and {int(df.duplicated().sum()):,} exact duplicate rows. DataNex’s cleaning workflow can preview missing-value handling and duplicate removal while preserving the source. Review row meaning before applying either change."}
    if "feature" in q or "correlat" in q or "model" in q or "prediction" in q:
        return {"intent": "unsupported_analysis", "source": "dataset_analysis", "answer": "I don’t have a saved model evaluation or prediction result connected to the React chat yet. The current React workspace supports profile, data quality, anomaly candidates and feature signals. Open the existing DataNex workspace for ML evaluation and prediction workflows."}
    return {"intent": "general_domain", "source": "industry_knowledge", "answer": f"{DOMAIN_GUIDANCE[industry]}\n\nI don’t have enough detail to run a specific analysis for that question. Ask about a field or result in the active dataset, or tell me what decision you’re trying to make."}
