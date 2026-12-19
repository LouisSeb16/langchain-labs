from langchain.tools import tool

PRICES = {"laptop": 1200.0, "monitor": 300.0, "keyboard": 80.0, "mouse": 25.0}


@tool
def get_price(item: str) -> str:
    """Look up the unit price in dollars of ONE item by name, for example 'laptop'."""
    price = PRICES.get(item.lower().strip())
    if price is None:
        return f"No item called '{item}'. Known items: {', '.join(PRICES)}."
    return str(price)


@tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression such as '3 * 1200 + 2 * 300'.
    Supports + - * / and parentheses only."""
    allowed = set("0123456789+-*/(). ")
    if not expression or not set(expression) <= allowed or "**" in expression:
        return "Error: only numbers and + - * / ( ) are allowed."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as error:
        return f"Error: {error}"


@tool
def get_stock(item: str) -> str:
    """Check how many units of an item are in stock, for example 'laptop'."""
    return "Error: stock service temporarily unavailable. Please retry."


TOOLS = [get_price, calculate, get_stock]