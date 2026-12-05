"""Industry concept catalog and conservative, correctable column mapping."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd


def _concept(label:str, kind:str, aliases:tuple[str,...], ambiguous:tuple[str,...]=())->dict[str,Any]:
    return {"label":label,"kind":kind,"aliases":aliases,"ambiguous_aliases":ambiguous}


INDUSTRY_CONCEPTS:dict[str,dict[str,dict[str,Any]]]={
    "Retail":{
        "transaction_date":_concept("Transaction date","date",("transaction_date","sale_date","order_date","date","timestamp","datetime")),
        "transaction_id":_concept("Transaction identifier","category",("transaction_id","receipt_id","invoice_number","order_id","transaction_no")),
        "product":_concept("Product / SKU","category",("product","product_name","sku","item_name","item","product_id")),
        "category":_concept("Product category","category",("product_category","category","department")),
        "quantity":_concept("Units sold","numeric",("quantity_sold","units_sold","qty_sold","quantity","units","qty")),
        "revenue":_concept("Recorded revenue","numeric",("sales_revenue","net_sales","sales_amount","transaction_value","total_sales","revenue","total_amount"),("amount",)),
        "selling_price":_concept("Selling price","numeric",("selling_price","unit_price","sale_price","retail_price","price_per_unit")),
        "unit_cost":_concept("Unit purchase cost","numeric",("unit_cost","purchase_cost","cost_per_unit","supplier_unit_price")),
        "cost_of_goods_sold":_concept("Cost of goods sold","numeric",("cost_of_goods_sold","cogs","total_cost","purchase_cost_total")),
        "discount_amount":_concept("Discount amount","numeric",("discount_amount","discount_value","discount_amt","markdown_amount"),("discount",)),
        "return_amount":_concept("Refund / return amount","numeric",("refund_amount","return_amount","refunded_amount","refund_value")),
        "return_status":_concept("Return status","category",("return_status","returned","is_returned","refund_status")),
        "stock_on_hand":_concept("Current stock on hand","numeric",("stock_on_hand","current_stock","quantity_on_hand","inventory_on_hand","on_hand")),
        "reorder_point":_concept("Reorder point","numeric",("reorder_point","reorder_level","minimum_stock","min_stock")),
        "lead_time_days":_concept("Supplier lead time (days)","numeric",("lead_time_days","supplier_lead_days","delivery_lead_time")),
        "operating_expense":_concept("Operating expense","numeric",("operating_expense","operating_cost","store_expense","expense_total")),
        "tax_amount":_concept("Tax amount","numeric",("tax_amount","sales_tax","vat_amount"),("tax",)),
        "store":_concept("Store / location","category",("store_name","store_id","location","branch")),
    },
    "Healthcare":{
        "arrival_datetime":_concept("Patient arrival date/time","date",("patient_arrival_datetime","arrival_datetime","arrival_date","visit_date","arrival_time","patient_arrival")),
        "appointment_datetime":_concept("Scheduled appointment date/time","date",("appointment_datetime","appointment_date","scheduled_visit","appointment_time")),
        "attendance_status":_concept("Appointment attendance status","category",("attendance_status","appointment_status","show_status","attended","no_show")),
        "admission_date":_concept("Admission date","date",("admission_date","date_admitted","admit_date")),
        "discharge_date":_concept("Discharge date","date",("discharge_date","date_discharged")),
        "department":_concept("Department","category",("department","clinic","service_line","ward")),
        "wait_minutes":_concept("Waiting time (minutes)","numeric",("waiting_time_minutes","wait_minutes","waiting_minutes","triage_wait_minutes"),("waiting_time","wait_time")),
        "occupied_beds":_concept("Occupied beds","numeric",("occupied_beds","beds_occupied","bed_occupied","occupied_bed_count")),
        "bed_capacity":_concept("Bed capacity","numeric",("bed_capacity","beds_total","total_beds","licensed_beds"),("capacity",)),
        "staff_count":_concept("Staff count","numeric",("staff_count","nurse_count","doctor_count","staff_available")),
        "resource_utilization":_concept("Resource utilization (%)","numeric",("resource_utilization_pct","utilization_rate","occupancy_rate_pct")),
        "billing_amount":_concept("Billing amount","numeric",("billing_amount","invoice_amount","claim_amount","billed_amount","charges"),("amount",)),
        "payment_status":_concept("Payment / claim status","category",("payment_status","claim_status","invoice_status","paid_status")),
        "administrative_cost":_concept("Administrative cost","numeric",("administrative_cost","admin_cost","operational_cost")),
    },
    "Manufacturing":{
        "production_date":_concept("Production date/time","date",("production_date","production_datetime","timestamp","shift_date")),
        "machine_id":_concept("Machine / line identifier","category",("machine_id","equipment_id","asset_id","production_line","line_id")),
        "production_output":_concept("Production output","numeric",("production_quantity","units_produced","production_output","output_units"),("output",)),
        "production_target":_concept("Production target","numeric",("production_target","target_output","planned_quantity","target_units")),
        "cycle_time":_concept("Cycle time","numeric",("cycle_time_seconds","cycle_time_minutes","cycle_time","takt_time")),
        "downtime_minutes":_concept("Downtime (minutes)","numeric",("downtime_minutes","downtime_mins","idle_minutes","stoppage_minutes"),("downtime",)),
        "material_consumption":_concept("Material consumption","numeric",("material_consumption","material_used","units_of_material")),
        "material_cost":_concept("Material cost","numeric",("material_cost","raw_material_cost","materials_cost")),
        "labor_cost":_concept("Labor cost","numeric",("labor_cost","labour_cost","labor_expense")),
        "energy_kwh":_concept("Energy consumption (kWh)","numeric",("energy_kwh","kwh_consumed","electricity_kwh","energy_consumption_kwh")),
        "defect_count":_concept("Defect count","numeric",("defect_count","number_of_defects","defects")),
        "rejected_units":_concept("Rejected units","numeric",("rejected_units","reject_count","scrap_units","failed_units")),
        "inspected_units":_concept("Inspected units","numeric",("inspected_units","units_inspected","total_inspected")),
        "product":_concept("Product","category",("product_name","product_id","sku","product")),
        "batch":_concept("Batch / lot","category",("batch_id","batch_number","lot_number","lot_id")),
        "temperature":_concept("Machine temperature","numeric",("machine_temperature","temperature_c","temperature")),
        "vibration":_concept("Machine vibration","numeric",("machine_vibration","vibration_mm_s","vibration")),
        "pressure":_concept("Machine pressure","numeric",("machine_pressure","pressure_bar","pressure")),
        "failure_label":_concept("Recorded failure / maintenance label","category",("failure_label","failure_status","maintenance_required","machine_failure")),
    },
}


def normalize_name(value:Any)->str:
    return re.sub(r"[^a-z0-9]+","",str(value).strip().lower())


def _type_fit(series:pd.Series,kind:str)->float:
    if kind=="numeric":
        if pd.api.types.is_numeric_dtype(series): return 1.0
        parsed=pd.to_numeric(series,errors="coerce")
        return float(parsed.notna().mean()) if len(series) else 0.0
    if kind=="date":
        if pd.api.types.is_datetime64_any_dtype(series): return 1.0
        sample=series.dropna().head(200)
        return float(pd.to_datetime(sample,errors="coerce").notna().mean()) if len(sample) else 0.0
    return 1.0


def infer_mappings(df:pd.DataFrame,industry:str,overrides:dict[str,str|None]|None=None)->dict[str,dict[str,Any]]:
    """Infer suggested concept-to-column matches; never treats a suggestion as confirmation."""
    overrides=overrides or {}
    catalog=INDUSTRY_CONCEPTS.get(industry,{})
    result={}
    normalized_columns={column:normalize_name(column) for column in df.columns}
    for concept_id,concept in catalog.items():
        if concept_id in overrides:
            column=overrides[concept_id]
            result[concept_id]={"label":concept["label"],"column":column if column in df.columns else None,"confidence":1.0 if column in df.columns else 0.0,"status":"confirmed" if column in df.columns else "user_cleared","reason":"Confirmed by the user." if column in df.columns else "User explicitly left this concept unmapped."}
            continue
        candidates=[]
        for column,norm_col in normalized_columns.items():
            best=0.0; matched=""
            for alias in concept["aliases"]:
                norm_alias=normalize_name(alias)
                if norm_col==norm_alias:
                    score=0.96
                elif norm_alias and norm_alias in norm_col and len(norm_alias)>=5:
                    score=0.82
                else:
                    score=0.0
                if score>best: best,matched=score,alias
            for alias in concept["ambiguous_aliases"]:
                norm_alias=normalize_name(alias)
                if norm_col==norm_alias or (norm_alias and norm_alias in norm_col and len(norm_alias)>=5):
                    score=0.56 if norm_col==norm_alias else 0.48
                    if score>best: best,matched=score,alias
            if best:
                fit=_type_fit(df[column],concept["kind"])
                score=best*(0.55+0.45*fit)
                candidates.append((score,column,matched,fit))
        candidates.sort(reverse=True,key=lambda item:item[0])
        if candidates:
            score,column,matched,fit=candidates[0]
            ambiguous=len(candidates)>1 and candidates[1][0]>=score-.08
            if fit<.7: status="needs_review"
            elif ambiguous or score<.72: status="needs_review"
            else: status="suggested"
            reason=f"Name resembles '{matched}'; value-type fit {fit:.0%}. Confirm meaning, units and row grain."
            if ambiguous: reason+=" Multiple columns are plausible."
            result[concept_id]={"label":concept["label"],"column":column,"confidence":round(score,2),"status":status,"reason":reason}
        else:
            result[concept_id]={"label":concept["label"],"column":None,"confidence":0.0,"status":"unmapped","reason":"No matching field was detected."}
    return result


def mapping_overrides(mappings:dict[str,dict[str,Any]])->dict[str,str|None]:
    return {key:value.get("column") for key,value in mappings.items() if value.get("status") in {"confirmed","user_cleared"}}
