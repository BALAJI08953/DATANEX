"""OCR extraction and constrained document schemas for supported business documents."""
from __future__ import annotations

import io
import re
from functools import lru_cache
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageFilter


MAX_DOCUMENT_BYTES=20*1024*1024
MAX_PDF_PAGES=20
SUPPORTED_SUFFIXES={"png","jpg","jpeg","tif","tiff","bmp","pdf"}


class OCRInputError(ValueError):pass
class OCRUnavailableError(RuntimeError):pass


DOCUMENT_SCHEMAS:dict[str,dict[str,dict[str,Any]]]={
    "Retail":{
        "retail_receipt":{"label":"Sales receipt","description":"Receipt totals and product lines; no customer identity fields.","fields":[("receipt_number","Receipt / invoice number","identifier",True),("transaction_date","Transaction date","date",True),("store","Store","text",False),("product_description","Product / item description","text",False),("quantity","Quantity","number",False),("unit_price","Unit price","amount",False),("subtotal","Subtotal","amount",False),("discount","Discount amount","amount",False),("tax","Tax amount","amount",False),("total","Total amount","amount",True)]},
        "retail_supplier_invoice":{"label":"Supplier invoice","description":"Supplier, purchase order, invoice and item/amount fields.","fields":[("supplier","Supplier","text",True),("invoice_number","Invoice number","identifier",True),("invoice_date","Invoice date","date",True),("purchase_order","Purchase order","identifier",False),("product_description","Product / material description","text",False),("quantity","Quantity","number",False),("unit_cost","Unit cost","amount",False),("subtotal","Subtotal","amount",False),("tax","Tax amount","amount",False),("total","Total amount","amount",True)]},
    },
    "Healthcare":{
        "healthcare_billing":{"label":"Administrative billing document","description":"Billing amounts and administrative status only; do not upload clinical notes or patient identifiers.","fields":[("document_id","Document / invoice identifier","identifier",True),("service_date","Service date","date",False),("department","Department","text",False),("billing_category","Billing category","text",False),("amount","Billed amount","amount",True),("payment_status","Payment status","status",False)]},
        "healthcare_resource_form":{"label":"Resource / operational form","description":"Administrative department and resource counts only; excludes diagnosis and treatment fields.","fields":[("document_id","Document identifier","identifier",True),("service_date","Record date","date",True),("department","Department","text",False),("occupied_beds","Occupied beds","number",False),("bed_capacity","Bed capacity","number",False),("staff_count","Staff count","number",False),("wait_minutes","Waiting time","number",False)]},
    },
    "Manufacturing":{
        "manufacturing_supplier_invoice":{"label":"Supplier invoice","description":"Supplier, PO, material and purchase totals.","fields":[("supplier","Supplier","text",True),("invoice_number","Invoice number","identifier",True),("invoice_date","Invoice date","date",True),("purchase_order","Purchase order","identifier",False),("material_description","Material description","text",False),("quantity","Quantity","number",False),("unit_cost","Unit cost","amount",False),("subtotal","Subtotal","amount",False),("tax","Tax amount","amount",False),("total","Total amount","amount",True)]},
        "manufacturing_quality_inspection":{"label":"Quality inspection sheet","description":"Batch and inspection counts; no machine-failure claim is inferred.","fields":[("document_id","Inspection document ID","identifier",True),("inspection_date","Inspection date","date",True),("product","Product","text",False),("batch","Batch / lot","identifier",False),("defect_count","Defect count","number",False),("inspected_units","Inspected units","number",False),("result","Inspection result","status",False)]},
        "manufacturing_work_order":{"label":"Maintenance work order","description":"Work order and downtime fields; OCR does not conclude equipment failure.","fields":[("document_id","Work order ID","identifier",True),("work_date","Work date","date",True),("machine","Machine / line","text",False),("work_description","Work description","text",False),("downtime","Recorded downtime","number",False),("status","Work order status","status",False)]},
    },
}


def document_types(industry:str)->dict[str,dict[str,Any]]:
    return DOCUMENT_SCHEMAS.get(industry,{})


def validate_upload(filename:str,content:bytes)->str:
    suffix=filename.rsplit(".",1)[-1].lower() if "." in filename else ""
    if suffix not in SUPPORTED_SUFFIXES:raise OCRInputError("Choose a PNG, JPG, TIFF, BMP, or PDF document.")
    if not content:raise OCRInputError("The selected document is empty.")
    if len(content)>MAX_DOCUMENT_BYTES:raise OCRInputError("Documents must be 20 MB or smaller.")
    if suffix=="pdf" and not content.startswith(b"%PDF-"):raise OCRInputError("This file does not have a valid PDF signature.")
    if suffix!="pdf":
        try:
            with Image.open(io.BytesIO(content)) as image:
                if image.width*image.height>40_000_000:raise OCRInputError("This image is too large to process safely. Resize it to 40 megapixels or less.")
                image.verify()
        except Exception as exc:raise OCRInputError("The image could not be decoded. Try a valid, unencrypted image file.") from exc
    return suffix


def _iter_pages(suffix:str,content:bytes):
    if suffix=="pdf":
        try:import pymupdf
        except ImportError as exc:raise OCRUnavailableError("PDF OCR needs PyMuPDF. Install the DataNex OCR dependencies and restart the app.") from exc
        try:document=pymupdf.open(stream=content,filetype="pdf")
        except Exception as exc:raise OCRInputError("The PDF could not be opened. Password-protected or damaged PDFs are not supported.") from exc
        if document.needs_pass:raise OCRInputError("Password-protected PDFs are not supported. Export an unlocked copy first.")
        if document.page_count>MAX_PDF_PAGES:raise OCRInputError(f"This PDF has {document.page_count} pages. The limit is {MAX_PDF_PAGES} pages per document.")
        if document.page_count<1:raise OCRInputError("The PDF contains no pages.")
        try:
            for page_number in range(document.page_count):
                page=document.load_page(page_number)
                rect=page.rect
                zoom=min(2.0,(40_000_000/max(float(rect.width*rect.height),1.0))**.5)
                pix=page.get_pixmap(matrix=pymupdf.Matrix(zoom,zoom),colorspace=pymupdf.csRGB,alpha=False)
                image=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
                yield image,page_number+1,(pix.width,pix.height),document.page_count
        finally:document.close()
    else:
        try:
            image=ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert("RGB")
            yield image,1,image.size,1
        except Exception as exc:raise OCRInputError("The image could not be decoded.") from exc


def preview_first_page(filename:str,content:bytes)->Image.Image:
    suffix=validate_upload(filename,content)
    try:return next(_iter_pages(suffix,content))[0]
    except StopIteration as exc:raise OCRInputError("The document contains no pages.") from exc


def _preprocess(image:Image.Image)->tuple[np.ndarray,float]:
    original_width,original_height=image.size
    gray=ImageOps.grayscale(ImageOps.exif_transpose(image))
    scale=min(2.0,max(1.0,1200/max(gray.width,1)))
    if scale>1.01:
        gray=gray.resize((int(gray.width*scale),int(gray.height*scale)),Image.Resampling.LANCZOS)
    gray=ImageOps.autocontrast(gray)
    gray=ImageEnhance.Contrast(gray).enhance(1.35)
    gray=gray.filter(ImageFilter.UnsharpMask(radius=1.2,percent=125,threshold=3))
    return np.asarray(gray.convert("RGB")),scale


@lru_cache(maxsize=1)
def _rapid_ocr_engine():
    try:
        from rapidocr import RapidOCR
        return RapidOCR()
    except ImportError as exc:
        raise OCRUnavailableError("OCR engine is missing. Install requirements with the DataNex virtual environment, then restart the app.") from exc
    except Exception as exc:
        raise OCRUnavailableError("RapidOCR could not load its CPU engine or model files. Check the OCR setup and network access for the first model download, then retry.") from exc


def recognize_document(filename:str,content:bytes,progress_callback:Callable[[int,int],None]|None=None)->dict[str,Any]:
    suffix=validate_upload(filename,content)
    engine=_rapid_ocr_engine()
    lines=[]; page_text=[]; elapsed=0.0; page_count=0
    for image,page_number,rendered_size,page_count_total in _iter_pages(suffix,content):
        page_count+=1
        array,scale=_preprocess(image)
        try:result=engine(array)
        except Exception as exc:raise OCRUnavailableError("OCR processing failed on this document. Try a clearer scan or a smaller image.") from exc
        elapsed+=float(getattr(result,"elapse",0.0) or 0.0)
        texts=list(getattr(result,"txts",None) or [])
        scores=list(getattr(result,"scores",None) or [])
        boxes=getattr(result,"boxes",None)
        if boxes is None:boxes=[]
        original_width,original_height=image.size
        for index,text in enumerate(texts):
            text=str(text).strip()
            if not text:continue
            box=[]
            if index<len(boxes):
                try:box=[[round(float(x)/scale),round(float(y)/scale)] for x,y in boxes[index]]
                except Exception:box=[]
            confidence=float(scores[index]) if index<len(scores) else 0.0
            line={"text":text,"confidence":round(max(0,min(confidence,1)),4),"page":page_number,"bbox":box,"page_size":[original_width,original_height]}
            lines.append(line)
        page_text.append("\n".join(line["text"] for line in lines if line["page"]==page_number))
        if progress_callback:progress_callback(page_number,page_count_total)
    full_text="\n".join(page_text).strip()
    if not full_text:raise OCRInputError("No readable text was found. Try a sharper, upright scan with better lighting.")
    return {"text":full_text,"lines":lines,"pages":page_count,"elapsed_seconds":round(elapsed,3),"engine":"RapidOCR ONNX Runtime CPU"}


FIELD_PATTERNS:dict[str,tuple[str,...]]={
    "receipt_number":(r"(?:receipt|invoice|transaction)\s*(?:no\.?|number|#|id)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,})",),
    "invoice_number":(r"invoice\s*(?:no\.?|number|#|id)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,})",),
    "document_id":(r"(?:document|inspection|work\s*order|invoice|form)\s*(?:no\.?|number|#|id)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,})",),
    "purchase_order":(r"(?:purchase\s*order|p\.?\s*o\.?)\s*(?:no\.?|number|#)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9/-]{2,})",),
    "transaction_date":(r"(?:date|transaction\s*date)\s*[:#-]?\s*(\d{1,4}[./-]\d{1,2}[./-]\d{2,4})",),
    "invoice_date":(r"(?:invoice\s*date|date)\s*[:#-]?\s*(\d{1,4}[./-]\d{1,2}[./-]\d{2,4})",),
    "service_date":(r"(?:service\s*date|date\s*of\s*service|date)\s*[:#-]?\s*(\d{1,4}[./-]\d{1,2}[./-]\d{2,4})",),
    "inspection_date":(r"(?:inspection\s*date|date)\s*[:#-]?\s*(\d{1,4}[./-]\d{1,2}[./-]\d{2,4})",),
    "work_date":(r"(?:work\s*date|date)\s*[:#-]?\s*(\d{1,4}[./-]\d{1,2}[./-]\d{2,4})",),
    "supplier":(r"(?:supplier|vendor|billed\s*from)\s*[:#-]?\s*(.{2,60})",),
    "store":(r"(?:store|retailer|location)\s*[:#-]?\s*(.{2,60})",),
    "department":(r"department\s*[:#-]?\s*(.{2,50})",),
    "billing_category":(r"(?:billing|service)\s*category\s*[:#-]?\s*(.{2,50})",),
    "payment_status":(r"(?:payment\s*status|status)\s*[:#-]?\s*(paid|unpaid|pending|overdue|rejected|denied|partial)",),
    "amount":(r"(?:billed\s*amount|amount\s*due|amount)\s*[:#-]?\s*[$€£₹]?\s*([\d,]+(?:\.\d{1,2})?)",),
    "subtotal":(r"subtotal\s*[:#-]?\s*[$€£₹]?\s*([\d,]+(?:\.\d{1,2})?)",),
    "discount":(r"(?:discount|markdown)\s*(?:amount)?\s*[:#-]?\s*[-$€£₹]?\s*([\d,]+(?:\.\d{1,2})?)",),
    "tax":(r"(?:tax|vat|gst)\s*(?:amount)?\s*[:#-]?\s*[$€£₹]?\s*([\d,]+(?:\.\d{1,2})?)",),
    "total":(r"(?:grand\s*total|total\s*due|total|amount\s*paid)\s*[:#-]?\s*[$€£₹]?\s*([\d,]+(?:\.\d{1,2})?)",),
    "unit_price":(r"(?:unit\s*price|selling\s*price|price\s*each)\s*[:#-]?\s*[$€£₹]?\s*([\d,]+(?:\.\d{1,2})?)",),
    "unit_cost":(r"(?:unit\s*cost|cost\s*per\s*unit|unit\s*price)\s*[:#-]?\s*[$€£₹]?\s*([\d,]+(?:\.\d{1,2})?)",),
    "quantity":(r"(?:quantity|qty|units)\s*[:#-]?\s*([\d,]+(?:\.\d+)?)",),
    "occupied_beds":(r"(?:occupied\s*beds|beds\s*occupied)\s*[:#-]?\s*(\d+)",),
    "bed_capacity":(r"(?:bed\s*capacity|total\s*beds|beds\s*available)\s*[:#-]?\s*(\d+)",),
    "staff_count":(r"(?:staff\s*count|staff\s*available|staffing)\s*[:#-]?\s*(\d+)",),
    "wait_minutes":(r"(?:waiting\s*time|wait\s*minutes)\s*[:#-]?\s*(\d+(?:\.\d+)?)",),
    "defect_count":(r"(?:defects?|defect\s*count)\s*[:#-]?\s*(\d+)",),
    "inspected_units":(r"(?:units\s*inspected|inspected\s*units|sample\s*size)\s*[:#-]?\s*(\d+)",),
    "result":(r"(?:inspection\s*result|result)\s*[:#-]?\s*(pass|fail|accepted|rejected)",),
    "product":(r"(?:product|product\s*name)\s*[:#-]?\s*(.{2,60})",),
    "batch":(r"(?:batch|lot)\s*(?:no\.?|number|#)?\s*[:#-]?\s*([A-Z0-9/-]{2,})",),
    "machine":(r"(?:machine|equipment|line)\s*(?:id|no\.?|number)?\s*[:#-]?\s*([A-Z0-9/-]{1,30})",),
    "work_description":(r"(?:work\s*description|maintenance\s*performed|description)\s*[:#-]?\s*(.{2,100})",),
    "downtime":(r"(?:downtime|idle\s*time)\s*(?:minutes|hours)?\s*[:#-]?\s*(\d+(?:\.\d+)?)",),
    "status":(r"(?:work\s*order\s*)?status\s*[:#-]?\s*(open|closed|pending|complete|completed)",),
    "material_description":(r"(?:material|item|description)\s*[:#-]?\s*(.{2,80})",),
    "product_description":(r"(?:item|product|description)\s*[:#-]?\s*(.{2,80})",),
}


def _find_field(key:str,lines:list[dict])->dict[str,Any]|None:
    for pattern in FIELD_PATTERNS.get(key,()):
        regex=re.compile(pattern,re.IGNORECASE)
        for line in lines:
            match=regex.search(line["text"])
            if match:
                value=match.group(1).strip(" :#-\t")
                if value:
                    pattern_quality=0.94 if any(word in pattern[:50].lower() for word in ("invoice","receipt","department","subtotal","grand","quantity")) else 0.82
                    return {"key":key,"value":value,"confidence":round(float(line["confidence"])*pattern_quality,3),"status":"extracted","source":{"page":line["page"],"bbox":line.get("bbox",[]),"text":line["text"]}}
    # Non-labeled dates are suggestions, not automatically considered a strong extraction.
    if key.endswith("date") or key.endswith("datetime"):
        for line in lines:
            match=re.search(r"\b(\d{1,4}[./-]\d{1,2}[./-]\d{2,4})\b",line["text"])
            if match:return {"key":key,"value":match.group(1),"confidence":round(float(line["confidence"])*.58,3),"status":"needs_review","source":{"page":line["page"],"bbox":line.get("bbox",[]),"text":line["text"]}}
    return {"key":key,"value":"","confidence":0.0,"status":"not_found","source":None}


def _extract_item_summary(lines:list[dict])->dict[str,Any]:
    found=[]
    pattern=re.compile(r"^(?P<description>[A-Za-z][A-Za-z0-9 &/'().-]{1,45}?)\s+(?P<quantity>\d+(?:\.\d+)?)\s+(?:x\s*)?[$€£₹]?(?P<price>[\d,]+\.\d{2})$",re.IGNORECASE)
    for line in lines:
        match=pattern.match(line["text"].strip())
        if match:
            found.append({"description":match.group("description").strip(),"quantity":match.group("quantity"),"unit_price":match.group("price"),"source":{"page":line["page"],"bbox":line.get("bbox",[]),"text":line["text"]},"confidence":line["confidence"]})
    return {"key":"line_items","value":found,"confidence":round(float(np.mean([i["confidence"] for i in found])),3) if found else 0.0,"status":"extracted" if found else "not_found","source":None}


def suggest_document_type(text:str,industry:str)->dict[str,Any]:
    content=text.lower(); schemas=document_types(industry)
    tokens={"retail_receipt":("receipt","subtotal","change","cashier"),"retail_supplier_invoice":("supplier","invoice","purchase order","vendor"),"healthcare_billing":("billing","amount due","payment status","service date"),"healthcare_resource_form":("bed capacity","occupied beds","staff count","waiting time"),"manufacturing_supplier_invoice":("supplier","invoice","purchase order","material"),"manufacturing_quality_inspection":("inspection","defect","inspected units","batch"),"manufacturing_work_order":("work order","maintenance","downtime","machine")}
    scores={key:sum(1 for token in tokens.get(key,()) if token in content) for key in schemas}
    if not scores or max(scores.values(),default=0)==0:return {"type":None,"confidence":0.0}
    ranked=sorted(scores.items(),key=lambda item:item[1],reverse=True)
    best=ranked[0]; second=ranked[1][1] if len(ranked)>1 else 0
    confidence=best[1]/max(sum(scores.values()),1)
    if best[1]==second:confidence*=.5
    return {"type":best[0],"confidence":round(confidence,2)}


def extract_fields(text_lines:list[dict],industry:str,document_type:str)->dict[str,Any]:
    schema=document_types(industry).get(document_type)
    if not schema:raise OCRInputError("This document type is not supported for the selected industry.")
    fields=[_find_field(key,text_lines) for key,_,_,_ in schema["fields"]]
    by_key={field["key"]:field for field in fields}
    # Dates and line-item fields are common schema additions; extraction remains optional and editable.
    all_lines=text_lines
    if document_type in {"retail_receipt","retail_supplier_invoice","manufacturing_supplier_invoice"}:
        item_summary=_extract_item_summary(all_lines)
        if item_summary["status"]=="extracted":
            by_key["line_items"]=item_summary
            fields.append(item_summary)
    guessed=suggest_document_type("\n".join(line["text"] for line in text_lines),industry)
    low=[field["key"] for field in fields if field["status"] in {"not_found","needs_review"}]
    return {"document_type":document_type,"schema_label":schema["label"],"fields":fields,
            "required_fields":[key for key,_,_,required in schema["fields"] if required],
            "missing_or_uncertain":low,"document_type_suggestion":guessed,"review_status":"pending"}


def validate_review(document_type:str,industry:str,extracted:dict[str,Any])->list[dict[str,str]]:
    schema=document_types(industry).get(document_type)
    if not schema:return [{"severity":"error","message":"Unsupported document type for this industry."}]
    issues=[];fields={field.get("key"):field for field in extracted.get("fields",[])}
    for key,label,kind,required in schema["fields"]:
        value=str(fields.get(key,{}).get("value","")).strip()
        if required and not value:issues.append({"severity":"error","message":f"Required field '{label}' is blank. Correct it before importing."})
        if value and kind in {"amount","number"}:
            cleaned=re.sub(r"[^0-9,.-]","",value).replace(",","")
            try:number=float(cleaned)
            except ValueError:issues.append({"severity":"error","message":f"'{label}' must be a number."});continue
            if number<0:issues.append({"severity":"error","message":f"'{label}' cannot be negative."})
        if value and kind=="date" and pd_to_datetime(value) is None:
            issues.append({"severity":"warning","message":f"'{label}' could not be interpreted as a date. Check the value before importing."})
    values={key:float(re.sub(r"[^0-9.-]","",str(fields.get(key,{}).get("value","")).replace(",","")) or "nan") for key in ("subtotal","tax","discount","total")}
    if all(np.isfinite(values[key]) for key in ("subtotal","tax","discount","total")):
        expected=values["subtotal"]+values["tax"]-values["discount"]
        if abs(expected-values["total"])>max(1.0,abs(values["total"])*.02):issues.append({"severity":"warning","message":f"Subtotal + tax − discount ({expected:,.2f}) does not match the extracted total ({values['total']:,.2f}). Verify the source document."})
    return issues


def pd_to_datetime(value:str):
    import pandas as pd
    parsed=pd.to_datetime(value,errors="coerce")
    return None if pd.isna(parsed) else parsed
