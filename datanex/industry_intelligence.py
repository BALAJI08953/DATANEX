"""Measured, industry-specific KPI calculations over confirmed/suitable semantics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .domain_knowledge import INDUSTRY_CONCEPTS, infer_mappings


def _number(df:pd.DataFrame,column:str|None)->pd.Series|None:
    if column is None or column not in df:return None
    return pd.to_numeric(df[column],errors="coerce")


def _ratio(numerator:float,denominator:float)->float|None:
    return float(numerator/denominator) if denominator else None


def _insight(finding:str,evidence:str,why:str,waste:str,improve:str,action:str,impact:str,confidence:str,horizon:str)->dict:
    return {"Finding":finding,"Evidence":evidence,"Business implication":why,
            "Where resources may be wasted":waste,"How the organization could improve":improve,
            "Recommended action":action,"Potential impact":impact,
            "Confidence and limitations":confidence,"Time horizon":horizon}


def _analysis_view(df:pd.DataFrame,industry:str,mappings:dict[str,dict])->dict:
    concepts=INDUSTRY_CONCEPTS.get(industry,{})
    # Use strong suggestions and user-confirmed semantics only. Ambiguous names stay out.
    columns={key:(entry.get("column") if entry.get("status") in {"suggested","confirmed"} else None)
             for key,entry in mappings.items()}
    kpis:list[dict]=[]; insights:list[dict]=[]; supported=[]; missing=[]; warnings=[]

    def add_kpi(label:str,value:str,explanation:str):
        kpis.append({"label":label,"value":value,"help":explanation})
    def add_missing(calculation:str,needs:str):
        missing.append({"analysis":calculation,"needs":needs})
    def observed_period(date_key:str)->str:
        column=columns.get(date_key)
        if not column:return "Dates are unavailable; time horizon cannot be established."
        dates=pd.to_datetime(df[column],errors="coerce").dropna()
        return f"Observed records from {dates.min().date()} through {dates.max().date()}. Historical description only."

    if industry=="Retail":
        qty=_number(df,columns.get("quantity")); price=_number(df,columns.get("selling_price")); rev=_number(df,columns.get("revenue"))
        revenue=rev if rev is not None and rev.notna().any() else (qty*price if qty is not None and price is not None else None)
        revenue_name=columns.get("revenue") or (f"{columns.get('quantity')} × {columns.get('selling_price')}" if revenue is not None else None)
        product=columns.get("product"); trx=columns.get("transaction_id")
        if revenue is not None:
            valid=revenue.dropna(); total=float(valid.sum()); supported.append("Recorded revenue")
            add_kpi("Recorded revenue",f"{total:,.2f}","Sum of the mapped revenue values, in dataset units; this is not profit.")
            if trx:
                transaction_values=pd.DataFrame({"id":df[trx],"revenue":revenue}).dropna(subset=["id","revenue"]).groupby("id")["revenue"].sum()
                if len(transaction_values):add_kpi("Average transaction value",f"{transaction_values.mean():,.2f}",f"Average revenue across {len(transaction_values):,} distinct {trx} values, in dataset units.")
            else:add_missing("Average transaction value","A transaction, receipt, or order identifier.")

            cogs=_number(df,columns.get("cost_of_goods_sold")); unit_cost=_number(df,columns.get("unit_cost"))
            if cogs is None and unit_cost is not None and qty is not None:cogs=unit_cost*qty
            if cogs is not None and cogs.notna().any():
                gross_profit=float(total-cogs.sum()); margin=_ratio(gross_profit,total)
                supported.extend(["Gross profit","Gross margin"])
                add_kpi("Gross profit",f"{gross_profit:,.2f}","Recorded revenue minus mapped product costs, in dataset units; operating expenses may not be included.")
                if margin is not None:add_kpi("Gross margin",f"{margin*100:.1f}%","Gross profit divided by recorded revenue; not net profit.")
                if columns.get("operating_expense"):
                    expenses=_number(df,columns["operating_expense"])
                    if expenses is not None and expenses.notna().any():
                        net=gross_profit-float(expenses.sum())
                        add_kpi("Net result after mapped operating expenses",f"{net:,.2f}","Gross profit minus the mapped operating expenses only; taxes and other unprovided costs may be excluded.")
                        supported.append("Net result after mapped operating expenses")
                else:add_missing("Net profit","Complete operating expenses and confirmation that all relevant expense categories are present.")
                if product:
                    by_product=pd.DataFrame({"product":df[product],"revenue":revenue,"cost":cogs}).dropna().groupby("product").sum(numeric_only=True)
                    if len(by_product)>=2:
                        by_product["profit"]=by_product["revenue"]-by_product["cost"]
                        lowest=by_product.sort_values("profit").iloc[0]
                        lowest_name=str(by_product.sort_values("profit").index[0])
                        insights.append(_insight(
                            f"{lowest_name} has the lowest recorded gross profit among the products compared.",
                            f"Mapped revenue {lowest['revenue']:,.2f} minus mapped product cost {lowest['cost']:,.2f} = {lowest['profit']:,.2f} dataset units.",
                            "The product contributes the least gross profit in these records; this is not proof that it is unprofitable after every cost.",
                            "Discounts, returns, supplier terms, and missing overhead can affect the comparison.",
                            "Review its selling price, purchase cost, discount policy, return records, and sales mix.",
                            "Check the underlying rows and cost definitions with the retail manager before changing price or assortment.",
                            f"Observed gross profit is {lowest['profit']:,.2f} dataset units. No hypothetical savings are calculated.",
                            "High for arithmetic if revenue and cost fields share units and row grain; medium for product meaning until mapped fields are confirmed.",
                            observed_period("transaction_date")))
            else:add_missing("Gross profit and gross margin","Revenue plus cost of goods sold, or unit purchase cost and units sold.")
            discount_col=columns.get("discount_amount")
            if discount_col:
                discounts=_number(df,discount_col)
                if discounts is not None and discounts.notna().any():
                    value=float(discounts.sum()); ratio=_ratio(value,total)
                    add_kpi("Recorded discounts",f"{value:,.2f}","Sum of the mapped discount amount, in dataset units; requires confirming whether this field is an amount rather than a percentage.")
                    supported.append("Recorded discounts")
                    if ratio is not None and value>0:
                        insights.append(_insight("Discount amounts are recorded for this dataset.",f"The mapped discount field totals {value:,.2f} dataset units, {ratio*100:.1f}% of recorded revenue.","Discounting reduces gross receipts, but the file does not establish whether promotions generated incremental sales.","A high discount share can compress margin if it is not offset by additional sales.","Compare discount amounts with unit costs and comparable non-promotional periods before changing offers.","Review discount policy by product and period; do not treat all recorded discounts as avoidable loss.","No incremental-revenue or profit impact is assumed.","Medium until amount-vs-rate semantics and currency are confirmed.",observed_period("transaction_date")))
            returned=columns.get("return_status"); refund=columns.get("return_amount")
            if refund:
                refund_values=_number(df,refund)
                if refund_values is not None and refund_values.notna().any():
                    amount=float(refund_values.sum()); add_kpi("Recorded refund / return amount",f"{amount:,.2f}","Sum of mapped refund values; confirm sign convention and whether the field represents refunds or returned sales.")
                    supported.append("Recorded refunds")
            elif returned:
                labels=df[returned].astype("string").str.strip().str.lower()
                is_return=labels.isin(["yes","true","1","returned","return","refunded"])
                denom=df[returned].notna().sum()
                if denom:
                    rate=float(is_return.sum()/denom*100); add_kpi("Rows marked as returned",f"{rate:.1f}%","Share of nonmissing mapped return-status rows marked yes/returned; not a financial loss estimate.")
                    supported.append("Return status rate")
        else:
            add_missing("Revenue and sales trend","Sales/revenue values, or unit selling price and units sold.")
        if columns.get("stock_on_hand") and qty is not None and product and columns.get("transaction_date"):
            dates=pd.to_datetime(df[columns["transaction_date"]],errors="coerce")
            span=max((dates.max()-dates.min()).total_seconds()/86400,0) if dates.notna().any() else 0
            stock=_number(df,columns["stock_on_hand"])
            if span>0 and stock is not None:
                temp=pd.DataFrame({"product":df[product],"qty":qty,"stock":stock,"date":dates}).dropna()
                latest=temp.sort_values("date").groupby("product").tail(1).set_index("product")["stock"]
                velocity=temp.groupby("product")["qty"].sum()/span
                days=(latest/velocity.replace(0,np.nan)).replace([np.inf,-np.inf],np.nan).dropna()
                if len(days):
                    product_name=str(days.idxmin()); days_left=float(days.min())
                    add_kpi("Lowest estimated stock cover",f"{days_left:.1f} days",f"Current-stock snapshot divided by recorded average daily units for {product_name}, using this file's date range.")
                    supported.append("Estimated stock cover for mapped products")
                    insights.append(_insight(f"{product_name} has the lowest estimated stock cover in the mapped product records.",f"Latest mapped stock {latest.loc[product_name]:,.0f}; average recorded sales velocity {velocity.loc[product_name]:.2f} units/day over {span:.0f} days; ratio {days_left:.1f} days.","This may help prioritize a stock review if the last stock value is a current snapshot and sales continue at the observed rate.","Potential shortage or excess exposure depends on supplier lead time, open orders, and whether stock counts are snapshots.","Check physical inventory, current orders, and supplier lead time before changing replenishment.","Review the SKU with the buyer; this is not an automatic reorder instruction.","No stockout probability or revenue loss is calculated.","Low-to-moderate; based on historical average velocity and assumed currentness of the last stock row.",observed_period("transaction_date")))
        else:
            add_missing("Days of inventory / reorder timing","Current stock by product, dated units sold, and supplier lead time or reorder point.")

    elif industry=="Healthcare":
        arrival_key="arrival_datetime" if columns.get("arrival_datetime") else "appointment_datetime"
        arrival_col=columns.get(arrival_key)
        if arrival_col:
            dates=pd.to_datetime(df[arrival_col],errors="coerce").dropna()
            if len(dates):
                counts=dates.dt.date.value_counts().sort_index(); peak_day=counts.idxmax()
                add_kpi("Dated patient/appointment records",f"{len(dates):,}",f"Count of nonmissing {arrival_col} values; this is record volume, not unique patients.")
                add_kpi("Busiest observed date",f"{peak_day} · {int(counts.max()):,} records","Maximum record count on one observed date; historical, not a future forecast.")
                supported.append("Dated arrival / appointment volume")
                if counts.size>=2:
                    by_weekday=dates.dt.day_name().value_counts(); busy=by_weekday.idxmax()
                    insights.append(_insight(f"Recorded visits are most frequent on {busy} in this dataset.",f"{int(by_weekday.max()):,} records; {int(by_weekday.min()):,} on the least frequent weekday.","Uneven recorded demand may be useful when administrators review appointment slots and staffing schedules.","The data does not establish staffing shortages, wait impact, or the reason for day-to-day differences.","Compare this pattern with rosters, appointment availability, holidays, and clinic hours.","Review scheduling coverage with operations staff; do not use this as a patient-care prioritization rule.","No staffing or financial saving is estimated.","High for date counts, subject to duplicate records and the dataset's row meaning.",observed_period(arrival_key)))
        else:add_missing("Arrival and appointment patterns","Arrival, visit, or scheduled appointment date/time.")
        wait_col=columns.get("wait_minutes")
        if wait_col:
            wait=_number(df,wait_col); wait=wait.dropna() if wait is not None else pd.Series(dtype=float)
            if len(wait):
                med=float(wait.median()); p90=float(wait.quantile(.9))
                add_kpi("Median recorded wait",f"{med:.1f} dataset units",f"Median of {len(wait):,} nonmissing {wait_col} values; confirm minutes and start/end definitions.")
                add_kpi("90th percentile wait",f"{p90:.1f} dataset units","9 in 10 valid rows are at or below this observed value; not a service target.")
                supported.append("Waiting-time distribution")
                if p90>med:
                    insights.append(_insight("A smaller set of visits has substantially longer recorded waits than the median.",f"Median {med:.1f}; 90th percentile {p90:.1f} for {len(wait):,} valid rows.","The upper tail can help administrators locate periods or departments for workflow review.","Long waits may reflect different patient needs or row definitions; they do not alone prove a bottleneck.","Break waits down by department, time, and visit type, then review the affected process with administrators.","Investigate the longest-wait records after validating how the field is measured.","No clinical outcome or labor savings is inferred.","High for the distribution; operational interpretation requires confirmed units and timestamps.",observed_period(arrival_key) if arrival_col else "No compatible visit date was mapped."))
        else:add_missing("Waiting-time analysis","A waiting-time field and confirmation of the unit (preferably minutes).")
        occ=_number(df,columns.get("occupied_beds")); cap=_number(df,columns.get("bed_capacity"))
        if occ is not None and cap is not None:
            ratio=(occ/cap.replace(0,np.nan)).where((occ>=0)&(occ<=cap)).dropna()
            if len(ratio):
                avg=float(ratio.mean()*100); add_kpi("Mean row-level bed occupancy",f"{avg:.1f}%",f"Mean of {len(ratio):,} valid occupied/capacity row ratios; rows should represent comparable snapshots.")
                supported.append("Bed occupancy")
                if avg>=85:
                    insights.append(_insight("Recorded bed occupancy averages at least 85% across valid rows.",f"Mean row-level occupancy {avg:.1f}% across {len(ratio):,} rows; this threshold is a review flag, not a safety standard.","Administrators may want to review capacity and discharge coordination during the represented periods.","Capacity pressure is possible, but row grain and unobserved units can change interpretation.","Check peak periods, staffed beds, and locally approved operational thresholds with the hospital team.","Review resource planning; this does not recommend clinical triage or care decisions.","No patient outcome or cost impact is calculated.","Moderate; dependent on row-level capacity semantics and valid snapshots.",observed_period(arrival_key) if arrival_col else "No compatible date field was mapped."))
        else:add_missing("Bed occupancy","Occupied beds and matching capacity by comparable time snapshot.")
        status_col=columns.get("attendance_status")
        if status_col:
            labels=df[status_col].astype("string").str.strip().str.lower(); valid=labels.notna()
            attended=labels.isin(["attended","attended appointment","show","showed","present","complete","completed","yes","true","1"])
            absent=labels.isin(["no-show","no show","noshow","absent","did not attend","missed","false","0"])
            known=valid & (attended|absent)
            if known.any():
                rate=float(attended[known].mean()*100); add_kpi("Attendance among recognized status labels",f"{rate:.1f}%",f"Computed from {int(known.sum()):,} rows mapped to attended vs no-show labels; confirm local codes.")
                supported.append("Appointment attendance description")
        amount=_number(df,columns.get("billing_amount")); payment=columns.get("payment_status")
        if amount is not None and payment:
            labels=df[payment].astype("string").str.strip().str.lower(); outstanding=labels.isin(["unpaid","pending","overdue","rejected","denied"])
            valid=outstanding & amount.notna()
            if valid.any():
                value=float(amount[valid].sum()); add_kpi("Billed amounts marked unpaid/pending",f"{value:,.2f}",f"Sum of mapped billing values with a status categorized as pending/unpaid; this is not confirmed collectible debt.")
                supported.append("Administrative payment-status review")
        else:add_missing("Payment-status review","Billing amounts plus payment or claim status fields; do not infer clinical decisions.")

    elif industry=="Manufacturing":
        output=_number(df,columns.get("production_output")); target=_number(df,columns.get("production_target"))
        if output is not None:
            total=float(output.sum()); add_kpi("Recorded production output",f"{total:,.2f}",f"Sum of {columns['production_output']} in source units; confirm units and reporting grain.")
            supported.append("Production output")
            if target is not None and target.sum()>0:
                attainment=float(output.sum()/target.sum()*100); add_kpi("Production vs target",f"{attainment:.1f}%","Total recorded output divided by total mapped target for matching rows.")
                supported.append("Production target attainment")
                if attainment<95:
                    insights.append(_insight("Recorded production is below the mapped target in aggregate.",f"Output {output.sum():,.2f}; target {target.sum():,.2f}; attainment {attainment:.1f}% across {int((output.notna()&target.notna()).sum()):,} matched rows.","The deviation may help production managers identify periods or lines for operational review.","A shortfall does not identify its cause; targets or row coverage may differ.","Compare periods, lines, cycle times, downtime, material availability, and target definitions.","Investigate the largest row-level output gaps before changing production plans.","No lost revenue or downtime cost is calculated.","High for arithmetic where output and target units/row grain match; not causal.",observed_period("production_date")))
        else:add_missing("Output and target attainment","Production output; add a matched target field for plan-vs-actual analysis.")
        inspected=_number(df,columns.get("inspected_units")); defect=_number(df,columns.get("defect_count")); reject=_number(df,columns.get("rejected_units"))
        bad=defect if defect is not None and defect.notna().any() else reject
        if inspected is not None and bad is not None:
            valid=(inspected>0)&(bad>=0)&(bad<=inspected)&inspected.notna()&bad.notna()
            if valid.any():
                rate=float(bad[valid].sum()/inspected[valid].sum()*100); add_kpi("Defect/reject share of inspected units",f"{rate:.2f}%",f"{int(bad[valid].sum()):,} defects/rejects divided by {int(inspected[valid].sum()):,} inspected units in {int(valid.sum()):,} valid rows.")
                supported.append("Quality rate")
                if columns.get("machine_id"):
                    by_machine=pd.DataFrame({"machine":df[columns["machine_id"]],"bad":bad,"inspected":inspected}).dropna().groupby("machine").sum(numeric_only=True)
                    by_machine=by_machine[by_machine["inspected"]>0]
                    if len(by_machine)>=2:
                        by_machine["rate"]=by_machine["bad"]/by_machine["inspected"]
                        highest=by_machine["rate"].idxmax(); val=float(by_machine.loc[highest,"rate"]*100)
                        insights.append(_insight(f"{highest} has the highest recorded reject/defect share among compared machines.",f"{by_machine.loc[highest,'bad']:,.0f} of {by_machine.loc[highest,'inspected']:,.0f} inspected units ({val:.2f}%).", "This association can help prioritize a quality-control review.","The comparison does not establish the machine caused the defects; product mix and inspection practices may differ.","Review batches, settings, material lots, and inspection records for this machine.","Inspect process records before maintenance or production changes.","No defect-related cost is estimated without rework/scrap value and cost fields.","Moderate; descriptive group comparison, not a causal finding.",observed_period("production_date")))
        else:add_missing("Defect/reject rate","Defect or rejected-unit count plus inspected or produced-unit denominator.")
        downtime=_number(df,columns.get("downtime_minutes"))
        if downtime is not None and downtime.notna().any():
            total_down=float(downtime.sum()); add_kpi("Recorded downtime",f"{total_down:,.2f} dataset units",f"Sum of {columns['downtime_minutes']}; confirm whether the source unit is minutes or hours.")
            supported.append("Recorded downtime")
        else:add_missing("Downtime summary","Downtime duration with confirmed unit and reporting interval.")
        energy=_number(df,columns.get("energy_kwh"))
        if energy is not None and output is not None and output.sum()>0:
            per=float(energy.sum()/output.sum()); add_kpi("Energy per production unit",f"{per:.4g} kWh/unit","Total mapped energy divided by total output; only comparable if both fields cover the same rows and interval.")
            supported.append("Energy intensity")
        if not columns.get("material_cost") and not columns.get("labor_cost"):
            add_missing("Production unit cost","Aligned material, labor, and other relevant costs plus production output.")

    if not supported:
        warnings.append("No industry KPIs were calculated because no compatible, sufficiently clear fields were mapped. Review the semantic field map or upload a dataset for this industry.")
    return {"industry":industry,"kpis":kpis,"insights":insights,"supported":supported,"missing":missing,"warnings":warnings}


def analyze_industry(df:pd.DataFrame,industry:str,overrides:dict[str,str|None]|None=None)->dict:
    mappings=infer_mappings(df,industry,overrides)
    # Inference confidence and user corrections are kept alongside the results for provenance.
    result=_analysis_view(df,industry,mappings)
    result["mappings"]=mappings
    result["rows"]=len(df); result["columns"]=len(df.columns)
    result["missing_cells"]=int(df.isna().sum().sum())
    return result
