def normalize_amount(amount: str | float | int) -> float:
    """Normalize comma/dot decimals for money"""
    if isinstance(amount, (int, float)):
        return float(amount)
    
    amount_str = str(amount).replace(" ", "")
    # Check if comma is used as decimal separator
    if "," in amount_str and "." not in amount_str:
        amount_str = amount_str.replace(",", ".")
    elif "," in amount_str and "." in amount_str:
        # e.g. 1.000,50 -> 1000.50
        if amount_str.index(",") > amount_str.index("."):
            amount_str = amount_str.replace(".", "").replace(",", ".")
        else: # e.g. 1,000.50 -> 1000.50
            amount_str = amount_str.replace(",", "")
            
    try:
        return float(amount_str)
    except ValueError:
        return 0.0
