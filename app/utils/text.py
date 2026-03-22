def split_name(full_name: str) -> tuple[str, str]:
    """Splits full name into firstName, lastName safely."""
    parts = str(full_name).strip().split()
    if not parts:
        return ("", "")
    if len(parts) == 1:
        return (parts[0], "")
    
    first_name = " ".join(parts[:-1])
    last_name = parts[-1]
    return (first_name, last_name)
