"""Retail tools, ported from tau2-bench's retail domain (MIT, Sierra Research) onto our SQLite store.

The behaviour of each write tool matches tau2-bench so that the reference
actions in the tasks produce the same expected database state.
"""

from __future__ import annotations

import json
import unicodedata
from typing import Any, Callable

from .db import RetailDB

READ_TOOLS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "get_item_details",
    "list_all_product_types",
    "calculate",
}
WRITE_TOOLS = {
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
}
OTHER_TOOLS = {"transfer_to_human_agents"}


class ToolError(Exception):
    """Raised by a tool when the request is invalid. Shown to the agent as an error."""


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.strip())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _is_gift_card(pm: dict) -> bool:
    return pm.get("source") == "gift_card"


class RetailTools:
    def __init__(self, db: RetailDB):
        self.db = db

    # ---- internal lookups ---------------------------------------------
    def _order(self, order_id: str) -> dict:
        order = self.db.get("orders", order_id)
        if order is None:
            raise ToolError("Order not found")
        return order

    def _user(self, user_id: str) -> dict:
        user = self.db.get("users", user_id)
        if user is None:
            raise ToolError("User not found")
        return user

    def _product(self, product_id: str) -> dict:
        product = self.db.get("products", product_id)
        if product is None:
            raise ToolError("Product not found")
        return product

    def _variant(self, product_id: str, item_id: str) -> dict:
        product = self._product(product_id)
        if item_id not in product["variants"]:
            raise ToolError("Variant not found")
        return product["variants"][item_id]

    def _payment_method(self, user: dict, pm_id: str) -> dict:
        if pm_id not in user["payment_methods"]:
            raise ToolError("Payment method not found")
        return user["payment_methods"][pm_id]

    @staticmethod
    def _check_items_in_order(order: dict, item_ids: list[str], msg: str) -> None:
        all_ids = [i["item_id"] for i in order["items"]]
        for item_id in item_ids:
            if item_ids.count(item_id) > all_ids.count(item_id):
                raise ToolError(msg.format(item_id=item_id))

    # ---- generic ------------------------------------------------------
    def calculate(self, expression: str) -> str:
        if not all(c in "0123456789+-*/(). " for c in expression):
            raise ToolError("Invalid characters in expression")
        try:
            return str(round(float(eval(expression, {"__builtins__": None}, {})), 2))
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"Invalid expression: {e}") from e

    def transfer_to_human_agents(self, summary: str) -> str:
        return "Transfer successful"

    # ---- read ---------------------------------------------------------
    def find_user_id_by_email(self, email: str) -> str:
        want = _fold(email)
        matches = [uid for uid, u in self.db.all("users") if _fold(u["email"]) == want]
        if len(matches) == 1:
            return matches[0]
        raise ToolError("User lookup is ambiguous" if matches else "User not found")

    def find_user_id_by_name_zip(self, first_name: str, last_name: str, zip: str) -> str:
        f, l = _fold(first_name), _fold(last_name)
        matches = [
            uid
            for uid, u in self.db.all("users")
            if _fold(u["name"]["first_name"]) == f
            and _fold(u["name"]["last_name"]) == l
            and u["address"]["zip"] == zip
        ]
        if len(matches) == 1:
            return matches[0]
        raise ToolError("User lookup is ambiguous" if matches else "User not found")

    def get_user_details(self, user_id: str) -> dict:
        return self._user(user_id)

    def get_order_details(self, order_id: str) -> dict:
        return self._order(order_id)

    def get_product_details(self, product_id: str) -> dict:
        return self._product(product_id)

    def get_item_details(self, item_id: str) -> dict:
        for _, product in self.db.all("products"):
            if item_id in product["variants"]:
                return product["variants"][item_id]
        raise ToolError("Item not found")

    def list_all_product_types(self) -> str:
        return json.dumps({p["name"]: pid for pid, p in self.db.all("products")}, sort_keys=True)

    # ---- write --------------------------------------------------------
    def cancel_pending_order(self, order_id: str, reason: str) -> dict:
        order = self._order(order_id)
        if order["status"] != "pending":
            raise ToolError("Non-pending order cannot be cancelled")
        if reason not in {"no longer needed", "ordered by mistake"}:
            raise ToolError("Invalid reason")
        user = self._user(order["user_id"])
        refunds = []
        for payment in order["payment_history"]:
            pm_id = payment["payment_method_id"]
            refunds.append(
                {"transaction_type": "refund", "amount": payment["amount"], "payment_method_id": pm_id}
            )
            pm = self._payment_method(user, pm_id)
            if _is_gift_card(pm):
                pm["balance"] = round(pm["balance"] + payment["amount"], 2)
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        order["payment_history"].extend(refunds)
        self.db.put("users", user["user_id"], user)
        self.db.put("orders", order_id, order)
        return order

    def exchange_delivered_order_items(
        self, order_id: str, item_ids: list[str], new_item_ids: list[str], payment_method_id: str
    ) -> dict:
        order = self._order(order_id)
        if order["status"] != "delivered":
            raise ToolError("Non-delivered order cannot be exchanged")
        self._check_items_in_order(order, item_ids, "Number of {item_id} not found.")
        if len(item_ids) != len(new_item_ids):
            raise ToolError("The number of items to be exchanged should match.")
        diff = 0.0
        for old_id, new_id in zip(item_ids, new_item_ids):
            item = next((i for i in order["items"] if i["item_id"] == old_id), None)
            if item is None:
                raise ToolError(f"Item {old_id} not found")
            variant = self._variant(item["product_id"], new_id)
            if not variant["available"]:
                raise ToolError(f"New item {new_id} not found or available")
            diff += variant["price"] - item["price"]
        diff = round(diff, 2)
        user = self._user(order["user_id"])
        pm = self._payment_method(user, payment_method_id)
        if _is_gift_card(pm) and pm["balance"] < diff:
            raise ToolError("Insufficient gift card balance to pay for the price difference")
        order["status"] = "exchange requested"
        order["exchange_items"] = sorted(item_ids)
        order["exchange_new_items"] = sorted(new_item_ids)
        order["exchange_payment_method_id"] = payment_method_id
        order["exchange_price_difference"] = diff
        self.db.put("orders", order_id, order)
        return order

    def modify_pending_order_address(
        self, order_id: str, address1: str, address2: str, city: str, state: str, country: str, zip: str
    ) -> dict:
        order = self._order(order_id)
        if "pending" not in order["status"]:
            raise ToolError("Non-pending order cannot be modified")
        order["address"] = dict(
            address1=address1, address2=address2, city=city, state=state, country=country, zip=zip
        )
        self.db.put("orders", order_id, order)
        return order

    def modify_pending_order_items(
        self, order_id: str, item_ids: list[str], new_item_ids: list[str], payment_method_id: str
    ) -> dict:
        order = self._order(order_id)
        if order["status"] != "pending":
            raise ToolError("Non-pending order cannot be modified")
        self._check_items_in_order(order, item_ids, "{item_id} not found")
        if len(item_ids) != len(new_item_ids):
            raise ToolError("The number of items to be exchanged should match")
        diff = 0.0
        variant = None
        for old_id, new_id in zip(item_ids, new_item_ids):
            if old_id == new_id:
                raise ToolError("The new item id should be different from the old item id")
            item = next((i for i in order["items"] if i["item_id"] == old_id), None)
            if item is None:
                raise ToolError(f"Item {old_id} not found")
            variant = self._variant(item["product_id"], new_id)
            if not variant["available"]:
                raise ToolError(f"New item {new_id} not found or available")
            diff += variant["price"] - item["price"]
        user = self._user(order["user_id"])
        pm = self._payment_method(user, payment_method_id)
        if _is_gift_card(pm) and pm["balance"] < diff:
            raise ToolError("Insufficient gift card balance to pay for the new item")
        order["payment_history"].append(
            {
                "transaction_type": "payment" if diff > 0 else "refund",
                "amount": abs(diff),
                "payment_method_id": payment_method_id,
            }
        )
        if _is_gift_card(pm):
            pm["balance"] = round(pm["balance"] - diff, 2)
        # Mirrors tau2-bench exactly, including using the last looked-up variant's price/options.
        for old_id, new_id in zip(item_ids, new_item_ids):
            item = next((i for i in order["items"] if i["item_id"] == old_id), None)
            if item is None:
                raise ToolError(f"Item {old_id} not found")
            item["item_id"] = new_id
            item["price"] = variant["price"]
            item["options"] = variant["options"]
        order["status"] = "pending (item modified)"
        self.db.put("users", user["user_id"], user)
        self.db.put("orders", order_id, order)
        return order

    def modify_pending_order_payment(self, order_id: str, payment_method_id: str) -> dict:
        order = self._order(order_id)
        if "pending" not in order["status"]:
            raise ToolError("Non-pending order cannot be modified")
        user = self._user(order["user_id"])
        pm = self._payment_method(user, payment_method_id)
        history = order["payment_history"]
        if len(history) != 1 or history[0]["transaction_type"] != "payment":
            raise ToolError("There should be exactly one payment for a pending order")
        old_pm_id = history[0]["payment_method_id"]
        if old_pm_id == payment_method_id:
            raise ToolError("The new payment method should be different from the current one")
        amount = history[0]["amount"]
        if _is_gift_card(pm) and pm["balance"] < amount:
            raise ToolError("Insufficient gift card balance to pay for the order")
        history.extend(
            [
                {"transaction_type": "payment", "amount": amount, "payment_method_id": payment_method_id},
                {"transaction_type": "refund", "amount": amount, "payment_method_id": old_pm_id},
            ]
        )
        if _is_gift_card(pm):
            pm["balance"] = round(pm["balance"] - amount, 2)
        old_pm = self._payment_method(user, old_pm_id)
        if _is_gift_card(old_pm):
            old_pm["balance"] = round(old_pm["balance"] + amount, 2)
        self.db.put("users", user["user_id"], user)
        self.db.put("orders", order_id, order)
        return order

    def modify_user_address(
        self, user_id: str, address1: str, address2: str, city: str, state: str, country: str, zip: str
    ) -> dict:
        user = self._user(user_id)
        user["address"] = dict(
            address1=address1, address2=address2, city=city, state=state, country=country, zip=zip
        )
        self.db.put("users", user_id, user)
        return user

    def return_delivered_order_items(
        self, order_id: str, item_ids: list[str], payment_method_id: str
    ) -> dict:
        order = self._order(order_id)
        if order["status"] != "delivered":
            raise ToolError("Non-delivered order cannot be returned")
        user = self._user(order["user_id"])
        pm = self._payment_method(user, payment_method_id)
        if not _is_gift_card(pm) and payment_method_id != order["payment_history"][0]["payment_method_id"]:
            raise ToolError("Payment method should be the original payment method")
        self._check_items_in_order(order, item_ids, "Some item not found")
        order["status"] = "return requested"
        order["return_items"] = sorted(item_ids)
        order["return_payment_method_id"] = payment_method_id
        self.db.put("orders", order_id, order)
        return order

    # ---- dispatch -----------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Run a tool. Returns (output_text, is_error)."""
        fn: Callable | None = getattr(self, name, None) if name in TOOL_NAMES else None
        if fn is None:
            return f"Error: unknown tool {name}", True
        try:
            result = fn(**arguments)
        except ToolError as e:
            return f"Error: {e}", True
        except TypeError as e:  # wrong / missing arguments
            return f"Error: invalid arguments: {e}", True
        return (result if isinstance(result, str) else json.dumps(result)), False


TOOL_NAMES = READ_TOOLS | WRITE_TOOLS | OTHER_TOOLS

_ORDER_ID = "The order id, such as '#W0000000'. Note the '#' at the start."
_PM_ID = "The payment method id, such as 'gift_card_0000000' or 'credit_card_0000000'. Look it up from the user or order details."
_ADDR = {
    "address1": {"type": "string", "description": "First line of the address, such as '123 Main St'."},
    "address2": {"type": "string", "description": "Second line, such as 'Apt 1', or ''."},
    "city": {"type": "string", "description": "City, such as 'San Francisco'."},
    "state": {"type": "string", "description": "State, such as 'CA'."},
    "country": {"type": "string", "description": "Country, such as 'USA'."},
    "zip": {"type": "string", "description": "Zip code, such as '12345'."},
}
_ITEM_LIST = {"type": "array", "items": {"type": "string"}}
_CONFIRM = " Before calling, list the action details and get explicit user confirmation (yes)."


def _tool(name: str, description: str, props: dict | None = None) -> dict:
    props = props or {}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props)},
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _tool("find_user_id_by_email", "Find a user id by email. Use this first to authenticate the user.",
          {"email": {"type": "string", "description": "The user's email, such as 'something@example.com'."}}),
    _tool("find_user_id_by_name_zip",
          "Find a user id by first name, last name and zip code. Only use this if the user can't be found by email or doesn't remember it.",
          {"first_name": {"type": "string"}, "last_name": {"type": "string"},
           "zip": {"type": "string", "description": "Zip code, such as '12345'."}}),
    _tool("get_user_details", "Get a user's profile, including address, payment methods and order ids.",
          {"user_id": {"type": "string", "description": "The user id, such as 'sara_doe_496'."}}),
    _tool("get_order_details", "Get the status and details of an order.",
          {"order_id": {"type": "string", "description": _ORDER_ID}}),
    _tool("get_product_details", "Get the inventory details (all variants) of a product. Product id is NOT the item id.",
          {"product_id": {"type": "string", "description": "The product id, such as '6086499569'."}}),
    _tool("get_item_details", "Get the inventory details of a single item (variant). Item id is NOT the product id.",
          {"item_id": {"type": "string", "description": "The item id, such as '1008292230'."}}),
    _tool("list_all_product_types", "List the name and product id of all 50 product types."),
    _tool("calculate", "Calculate a math expression with numbers, + - * / and parentheses.",
          {"expression": {"type": "string", "description": "Such as '2 + 2'."}}),
    _tool("cancel_pending_order",
          "Cancel a pending order. Processed or delivered orders cannot be cancelled. Gift card payments are refunded immediately, others in 5-7 business days." + _CONFIRM,
          {"order_id": {"type": "string", "description": _ORDER_ID},
           "reason": {"type": "string", "enum": ["no longer needed", "ordered by mistake"]}}),
    _tool("modify_pending_order_address", "Change the shipping address of a pending order." + _CONFIRM,
          {"order_id": {"type": "string", "description": _ORDER_ID}, **_ADDR}),
    _tool("modify_pending_order_items",
          "Swap items in a pending order for other variants of the same product. Can only be called ONCE per order, so collect every item first." + _CONFIRM,
          {"order_id": {"type": "string", "description": _ORDER_ID},
           "item_ids": {**_ITEM_LIST, "description": "Item ids to change. Duplicates allowed."},
           "new_item_ids": {**_ITEM_LIST, "description": "New item ids, same position and same product as item_ids."},
           "payment_method_id": {"type": "string", "description": _PM_ID}}),
    _tool("modify_pending_order_payment", "Change the payment method of a pending order." + _CONFIRM,
          {"order_id": {"type": "string", "description": _ORDER_ID},
           "payment_method_id": {"type": "string", "description": _PM_ID}}),
    _tool("modify_user_address", "Change a user's default address." + _CONFIRM,
          {"user_id": {"type": "string", "description": "The user id, such as 'sara_doe_496'."}, **_ADDR}),
    _tool("return_delivered_order_items",
          "Return some items of a delivered order. The refund goes to the original payment method or an existing gift card." + _CONFIRM,
          {"order_id": {"type": "string", "description": _ORDER_ID},
           "item_ids": {**_ITEM_LIST, "description": "Item ids to return. Duplicates allowed."},
           "payment_method_id": {"type": "string", "description": _PM_ID}}),
    _tool("exchange_delivered_order_items",
          "Exchange items in a delivered order for other variants of the same product. Can only be done once per order, so collect every item first." + _CONFIRM,
          {"order_id": {"type": "string", "description": _ORDER_ID},
           "item_ids": {**_ITEM_LIST, "description": "Item ids to exchange. Duplicates allowed."},
           "new_item_ids": {**_ITEM_LIST, "description": "New item ids, same position and same product as item_ids."},
           "payment_method_id": {"type": "string", "description": _PM_ID}}),
    _tool("transfer_to_human_agents",
          "Transfer the user to a human agent. Only if the user explicitly asks for one, or the request can't be handled with the policy and tools.",
          {"summary": {"type": "string", "description": "A summary of the user's issue."}}),
]
