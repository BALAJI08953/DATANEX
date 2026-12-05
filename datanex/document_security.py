"""At-rest protection for OCR documents and extracted fields."""
from __future__ import annotations

import base64
import ctypes
import os
from ctypes import wintypes


class DocumentEncryptionError(RuntimeError):pass


class _DataBlob(ctypes.Structure):
    _fields_=[("cbData",wintypes.DWORD),("pbData",ctypes.POINTER(ctypes.c_byte))]


def _dpapi(data:bytes,protect:bool)->bytes:
    if os.name!="nt":raise DocumentEncryptionError("Document encryption needs Windows DPAPI or an explicitly configured encryption backend on this operating system.")
    crypt32=ctypes.WinDLL("Crypt32",use_last_error=True)
    kernel32=ctypes.WinDLL("Kernel32",use_last_error=True)
    crypt32.CryptProtectData.argtypes=[ctypes.POINTER(_DataBlob),wintypes.LPCWSTR,ctypes.POINTER(_DataBlob),wintypes.LPVOID,wintypes.LPVOID,wintypes.DWORD,ctypes.POINTER(_DataBlob)]
    crypt32.CryptProtectData.restype=wintypes.BOOL
    crypt32.CryptUnprotectData.argtypes=[ctypes.POINTER(_DataBlob),ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(_DataBlob),wintypes.LPVOID,wintypes.LPVOID,wintypes.DWORD,ctypes.POINTER(_DataBlob)]
    crypt32.CryptUnprotectData.restype=wintypes.BOOL
    kernel32.LocalFree.argtypes=[wintypes.HLOCAL];kernel32.LocalFree.restype=wintypes.HLOCAL
    source=ctypes.create_string_buffer(data)
    input_blob=_DataBlob(len(data),ctypes.cast(source,ctypes.POINTER(ctypes.c_byte)))
    output_blob=_DataBlob()
    if protect:
        ok=crypt32.CryptProtectData(ctypes.byref(input_blob),"DataNex OCR document",None,None,None,0x1,ctypes.byref(output_blob))
    else:
        description=ctypes.c_void_p()
        ok=crypt32.CryptUnprotectData(ctypes.byref(input_blob),ctypes.byref(description),None,None,None,0x1,ctypes.byref(output_blob))
        if description:kernel32.LocalFree(description)
    if not ok:raise OSError(ctypes.get_last_error(),"Windows document protection failed.")
    try:return ctypes.string_at(output_blob.pbData,output_blob.cbData)
    finally:kernel32.LocalFree(output_blob.pbData)


def protect_bytes(data:bytes)->bytes:
    return b"DNXDP1"+_dpapi(data,True)


def unprotect_bytes(data:bytes)->bytes:
    if not data.startswith(b"DNXDP1"):raise DocumentEncryptionError("Protected document data has an unknown format.")
    return _dpapi(data[6:],False)


def protect_text(value:str)->str:
    return "DPAPI1:"+base64.b64encode(protect_bytes(value.encode("utf-8"))).decode("ascii")


def unprotect_text(value:str)->str:
    if not value.startswith("DPAPI1:"):raise DocumentEncryptionError("Protected document metadata has an unknown format.")
    return unprotect_bytes(base64.b64decode(value[7:])).decode("utf-8")
