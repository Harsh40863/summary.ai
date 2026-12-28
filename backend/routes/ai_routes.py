import io
import sys
import os

# Resolve paths relative to this file so imports work from any working directory (e.g. Vercel)
_routes_dir = os.path.dirname(os.path.abspath(__file__))   # backend/routes/
_backend_dir = os.path.dirname(_routes_dir)                # backend/
_summary_ai_dir = os.path.join(_backend_dir, "summary.ai") # backend/summary.ai/
for _p in [_backend_dir, _summary_ai_dir]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import APIRouter, HTTPException, Depends, File, UploadFile, Request, Response
from typing import List
from auth import get_current_user, get_user_blob_prefix
from rate_limiter import enforce_rate_limit, get_rate_limit_status
from datetime import datetime

# Import backend models and logic
from models import (
    QueryRequest,
    QueryResponse,
    UploadResponse,
    BlobUploadRequest,
    SupportedLanguagesResponse,
    HealthResponse,
    DocumentsResponse,
    DocumentInfo,
    TranslationInfo,
)
from logic import get_search_engine, DocumentSearchEngine
from translation.redis_translator import get_supported_languages
from uploadmdb.db_ingest import delete_document_from_db

router = APIRouter()

def get_engine_for_user(current_email: str = Depends(get_current_user)) -> DocumentSearchEngine:
    try:
        engine = get_search_engine(current_email)
        return engine
    except Exception as e:
        raise HTTPException(status_code=500, detail="Search engine initialization failed")

@router.get("/health", response_model=HealthResponse)
def health_check(engine: DocumentSearchEngine = Depends(get_engine_for_user)):
    try:
        health_data = engine.health_check()
        return HealthResponse(**health_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/languages", response_model=SupportedLanguagesResponse)
def get_languages(current_email: str = Depends(get_current_user)):
    try:
        return SupportedLanguagesResponse(
            languages=get_supported_languages(),
            default="en",
            note="Translation available for search and think actions."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to get supported languages")

@router.post("/upload", response_model=UploadResponse)
def upload_files(
    files: List[UploadFile] = File(...),
    engine: DocumentSearchEngine = Depends(get_engine_for_user)
):
    try:
        allowed_extensions = {'.pdf', '.docx', '.pptx', '.txt', '.jpg', '.jpeg', '.png'}
        for file in files:
            if not file.filename:
                raise HTTPException(status_code=400, detail="File must have a filename")
            file_ext = os.path.splitext(file.filename.lower())[1]
            if file_ext not in allowed_extensions:
                raise HTTPException(status_code=400, detail=f"File type not supported: {file.filename}")
        
        upload_results = engine.upload_files(files)
        success_count = sum(1 for result in upload_results if result.get('status') == 'success')
        return UploadResponse(
            success=success_count > 0,
            message=f"Successfully uploaded {success_count}/{len(files)} files",
            uploaded_files=upload_results,
            timestamp=datetime.now().isoformat()
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}")


class _BlobFileWrapper:
    """Minimal UploadFile-compatible wrapper for files fetched from Vercel Blob."""

    def __init__(self, filename: str, content: bytes):
        self.filename = filename
        self.file = io.BytesIO(content)


@router.post("/upload/from-blob", response_model=UploadResponse)
def upload_files_from_blob(
    request: BlobUploadRequest,
    current_email: str = Depends(get_current_user),
    engine: DocumentSearchEngine = Depends(get_engine_for_user),
):
    """Ingest large files (> 4.5 MB) uploaded directly from browser to private Vercel Blob."""
    if not request.files:
        raise HTTPException(status_code=400, detail="No files provided")

    allowed_extensions = {'.pdf', '.docx', '.pptx', '.txt', '.jpg', '.jpeg', '.png'}
    expected_prefix = get_user_blob_prefix(current_email)

    for item in request.files:
        if not item.filename:
            raise HTTPException(status_code=400, detail="File must have a filename")
        file_ext = os.path.splitext(item.filename.lower())[1]
        if file_ext not in allowed_extensions:
            raise HTTPException(status_code=400, detail=f"File type not supported: {item.filename}")
        if ".." in item.blob_pathname or not item.blob_pathname.startswith(expected_prefix):
            raise HTTPException(status_code=403, detail="Invalid blob path for current user")

    if not os.getenv("BLOB_READ_WRITE_TOKEN") and not os.getenv("BLOB_STORE_ID"):
        raise HTTPException(
            status_code=503,
            detail="Vercel Blob storage is not configured on the server yet.",
        )

    try:
        from vercel.blob import sync as vercel_blob
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="vercel-blob Python SDK is not installed on the server.",
        )

    wrappers = []
    blob_paths_to_delete = [item.blob_pathname for item in request.files]
    try:
        for item in request.files:
            result = vercel_blob.get_blob(item.blob_pathname, access="private")
            wrappers.append(_BlobFileWrapper(item.filename, result.body))

        upload_results = engine.upload_files(wrappers)
        success_count = sum(1 for r in upload_results if r.get("status") == "success")
        return UploadResponse(
            success=success_count > 0,
            message=f"Successfully uploaded {success_count}/{len(request.files)} files",
            uploaded_files=upload_results,
            timestamp=datetime.now().isoformat(),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Blob upload ingestion failed: {str(e)}")
    finally:
        # Delete temporary blobs after text/embedding ingestion so Hobby 1 GB Blob storage stays near 0.
        for blob_path in blob_paths_to_delete:
            try:
                vercel_blob.delete_blob(blob_path)
            except Exception as del_err:
                print(f"Warning: Failed to delete temporary blob {blob_path}: {del_err}")

@router.get("/rate-limit")
def rate_limit_status(
    http_request: Request,
    current_email: str = Depends(get_current_user),
):
    return get_rate_limit_status(http_request)


@router.post("/query", response_model=QueryResponse)
def process_query(
    request: QueryRequest,
    http_request: Request,
    response: Response,
    engine: DocumentSearchEngine = Depends(get_engine_for_user)
):
    try:
        from translation.redis_translator import is_supported_language, translate_response
        valid_actions = ['search', 'explore', 'think']
        if request.action.lower() not in valid_actions:
            raise HTTPException(status_code=400, detail=f"Invalid action '{request.action}'")
            
        if request.translate_to and request.translate_to != 'en' and request.action.lower() in ['search', 'think']:
            if not is_supported_language(request.translate_to):
                raise HTTPException(status_code=400, detail=f"Unsupported language: {request.translate_to}")

        # Enforce per-IP minute, per-IP daily, and global daily quotas before invoking AI APIs
        enforce_rate_limit(http_request, response)
                
        result = engine.process_query(request.query, request.action, request.threshold)
        
        if request.translate_to and request.translate_to != 'en' and request.action.lower() in ['search', 'think']:
            result = translate_response(result, request.translate_to)
            
        if not result['success']:
            return QueryResponse(
                success=False,
                message=result['message'],
                results=[],
                action=request.action,
                timestamp=datetime.now().isoformat(),
                query=request.query,
                translation=TranslationInfo(**result['translation']) if 'translation' in result else None
            )
            
        return QueryResponse(
            success=True,
            message=result['message'],
            results=result['results'],
            action=request.action,
            timestamp=datetime.now().isoformat(),
            query=request.query,
            translation=TranslationInfo(**result['translation']) if 'translation' in result else None
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@router.get("/documents", response_model=DocumentsResponse)
def get_documents_info(engine: DocumentSearchEngine = Depends(get_engine_for_user)):
    try:
        doc_info = engine.get_documents_info()
        return DocumentsResponse(
            total_documents=doc_info['total_documents'],
            documents=[DocumentInfo(**doc) for doc in doc_info['documents']],
            clusters=doc_info['clusters'],
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to retrieve documents information")

@router.post("/documents/reload")
def reload_documents(engine: DocumentSearchEngine = Depends(get_engine_for_user)):
    try:
        engine.reload_documents()
        doc_info = engine.get_documents_info()
        return {
            "success": True,
            "message": "Documents reloaded successfully",
            "document_count": doc_info['total_documents'],
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to reload documents")

@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str, current_email: str = Depends(get_current_user), engine: DocumentSearchEngine = Depends(get_engine_for_user)):
    try:
        success = delete_document_from_db(doc_id, current_email)
        if not success:
            raise HTTPException(status_code=404, detail="Document not found or could not be deleted")
        
        # Reload the search engine's in-memory cache to reflect the deletion
        engine.reload_documents()
        return {"success": True, "message": "Document deleted successfully"}
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")
