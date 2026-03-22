import base64
from typing import List
import io
import PyPDF2

from app.models import FileAttachment
from app.logging_utils import get_logger

logger = get_logger(__name__)

def parse_attachments(files: List[FileAttachment]) -> str:
    """
    Decodes attachments and extracts text if possible.
    Returns a combined string of all extracted file contents.
    In a real massive setup, this might use OCR for images.
    """
    if not files:
        return ""
        
    extracted_texts = []
    
    for file in files:
        try:
            content_bytes = base64.b64decode(file.content_base64)
            
            # Simple fallback for PDFs/Text: Just providing size/type if we don't have pdftotext installed,
            # but ideally we extract text here. 
            # Using basic text decode for strings if possible.
            extracted_text = f"--- FILEDATA: {file.filename} ({file.mime_type}) ---\n"
            
            if "text/plain" in file.mime_type or "text/csv" in file.mime_type:
                extracted_text += content_bytes.decode('utf-8', errors='ignore')
            elif "application/pdf" in file.mime_type:
                try:
                    pdf_reader = PyPDF2.PdfReader(io.BytesIO(content_bytes))
                    pdf_text = []
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            pdf_text.append(page_text)
                    extracted_text += "\n".join(pdf_text) if pdf_text else "[PDF was image-only or could not be extracted; OCR needed]"
                except Exception as e:
                    extracted_text += f"[PDF parsing failed: {str(e)}]"
            else:
                extracted_text += f"[Binary file of size {len(content_bytes)} bytes]"
                
            extracted_texts.append(extracted_text)
            logger.info("attachment_parsed", filename=file.filename, size=len(content_bytes))
        except Exception as e:
            logger.error("attachment_parse_failed", filename=file.filename, error=str(e))
            
    return "\n\n".join(extracted_texts)
