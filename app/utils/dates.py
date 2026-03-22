import re

def parse_iso_date(date_str: str) -> str:
    """Ensure date is formatted YYYY-MM-DD for Tripletex"""
    if not date_str:
        return ""
    # Very basic validation / normalization if needed
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", date_str)
    if match:
        return match.group(0)
    # If it's DD.MM.YYYY
    match_no = re.search(r"(\d{2})\.(\d{2})\.(\d{4})", date_str)
    if match_no:
        return f"{match_no.group(3)}-{match_no.group(2)}-{match_no.group(1)}"
        
    return date_str # Fallback to original, let Tripletex reject if bad
