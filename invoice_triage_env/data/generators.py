"""
Deterministic data generators for invoice triage scenarios.

Generates realistic invoices, purchase orders, and vendor records
for each task difficulty level.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from typing import Any


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LineItem:
    description: str
    quantity: int
    unit_price: float
    total: float


@dataclass
class Invoice:
    invoice_id: str
    vendor_name: str
    vendor_id: str
    invoice_date: str
    due_date: str
    po_reference: str | None
    line_items: list[LineItem]
    subtotal: float
    tax: float
    total: float
    currency: str = "USD"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class PurchaseOrder:
    po_id: str
    vendor_name: str
    vendor_id: str
    date_issued: str
    expiry_date: str
    line_items: list[LineItem]
    total_approved: float
    amount_fulfilled: float = 0.0
    status: str = "active"
    currency: str = "USD"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VendorRecord:
    vendor_id: str
    vendor_name: str
    risk_level: str  # "low", "medium", "high"
    total_invoices_ytd: int
    total_paid_ytd: float
    on_watch_list: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Scenario:
    """A complete scenario for one task."""
    task_name: str
    invoices: list[Invoice]
    purchase_orders: dict[str, PurchaseOrder]       # keyed by po_id
    vendors: dict[str, VendorRecord]                # keyed by vendor_id
    ground_truth: dict[str, GroundTruth]            # keyed by invoice_id


@dataclass
class GroundTruth:
    """Expected correct action for a single invoice."""
    invoice_id: str
    correct_action: str  # "approve", "reject", "flag", "clarify"
    flag_type: str | None = None  # "duplicate", "amount_mismatch", "suspicious_vendor", etc.
    reasoning_keywords: list[str] = field(default_factory=list)
    difficulty_weight: float = 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BASE_DATE = date(2026, 3, 15)


def _date_str(d: date) -> str:
    return d.isoformat()


def _make_line_items(items: list[tuple[str, int, float]]) -> list[LineItem]:
    return [
        LineItem(description=desc, quantity=qty, unit_price=price,
                 total=round(qty * price, 2))
        for desc, qty, price in items
    ]


def _sum_line_items(items: list[LineItem]) -> float:
    return round(sum(i.total for i in items), 2)


# ---------------------------------------------------------------------------
# Task 1 — basic_validation (EASY, 5 invoices)
# ---------------------------------------------------------------------------

def _generate_basic_validation() -> Scenario:
    """Five invoices with clear-cut decisions."""

    # ---- Vendors ----
    vendors = {
        "V001": VendorRecord("V001", "Acme Office Supplies", "low", 24, 15200.00),
        "V002": VendorRecord("V002", "TechParts Inc.", "low", 12, 8400.00),
        "V003": VendorRecord("V003", "Global Logistics Ltd.", "medium", 6, 32000.00),
    }

    # ---- Purchase Orders ----
    po1_items = _make_line_items([
        ("A4 Paper (Box of 10 reams)", 5, 42.00),
        ("Ballpoint Pens (Pack of 50)", 3, 18.50),
    ])
    po1 = PurchaseOrder(
        po_id="PO-2026-001", vendor_name="Acme Office Supplies", vendor_id="V001",
        date_issued=_date_str(_BASE_DATE - timedelta(days=30)),
        expiry_date=_date_str(_BASE_DATE + timedelta(days=60)),
        line_items=po1_items, total_approved=_sum_line_items(po1_items),
    )

    po2_items = _make_line_items([
        ("USB-C Hub (7-port)", 10, 35.00),
        ("HDMI Cable (2m)", 20, 8.99),
    ])
    po2 = PurchaseOrder(
        po_id="PO-2026-002", vendor_name="TechParts Inc.", vendor_id="V002",
        date_issued=_date_str(_BASE_DATE - timedelta(days=15)),
        expiry_date=_date_str(_BASE_DATE + timedelta(days=90)),
        line_items=po2_items, total_approved=_sum_line_items(po2_items),
    )

    po3_items = _make_line_items([
        ("Freight Shipping — Zone A", 1, 1250.00),
    ])
    po3 = PurchaseOrder(
        po_id="PO-2026-003", vendor_name="Global Logistics Ltd.", vendor_id="V003",
        date_issued=_date_str(_BASE_DATE - timedelta(days=20)),
        expiry_date=_date_str(_BASE_DATE + timedelta(days=45)),
        line_items=po3_items, total_approved=1250.00,
    )

    purchase_orders = {po.po_id: po for po in [po1, po2, po3]}

    # ---- Invoices ----
    # INV-001: Valid, matches PO-2026-001 exactly → APPROVE
    inv1_items = po1_items[:]
    inv1_subtotal = _sum_line_items(inv1_items)
    inv1_tax = round(inv1_subtotal * 0.08, 2)
    inv1 = Invoice(
        invoice_id="INV-001", vendor_name="Acme Office Supplies", vendor_id="V001",
        invoice_date=_date_str(_BASE_DATE), due_date=_date_str(_BASE_DATE + timedelta(days=30)),
        po_reference="PO-2026-001", line_items=inv1_items,
        subtotal=inv1_subtotal, tax=inv1_tax, total=round(inv1_subtotal + inv1_tax, 2),
    )

    # INV-002: Valid, matches PO-2026-002 exactly → APPROVE
    inv2_items = po2_items[:]
    inv2_subtotal = _sum_line_items(inv2_items)
    inv2_tax = round(inv2_subtotal * 0.08, 2)
    inv2 = Invoice(
        invoice_id="INV-002", vendor_name="TechParts Inc.", vendor_id="V002",
        invoice_date=_date_str(_BASE_DATE + timedelta(days=1)),
        due_date=_date_str(_BASE_DATE + timedelta(days=31)),
        po_reference="PO-2026-002", line_items=inv2_items,
        subtotal=inv2_subtotal, tax=inv2_tax, total=round(inv2_subtotal + inv2_tax, 2),
    )

    # INV-003: Wrong amount — overcharges by $200 on first item → REJECT
    inv3_items = _make_line_items([
        ("Freight Shipping — Zone A", 1, 1450.00),  # PO says 1250
    ])
    inv3_subtotal = _sum_line_items(inv3_items)
    inv3_tax = round(inv3_subtotal * 0.08, 2)
    inv3 = Invoice(
        invoice_id="INV-003", vendor_name="Global Logistics Ltd.", vendor_id="V003",
        invoice_date=_date_str(_BASE_DATE + timedelta(days=2)),
        due_date=_date_str(_BASE_DATE + timedelta(days=32)),
        po_reference="PO-2026-003", line_items=inv3_items,
        subtotal=inv3_subtotal, tax=inv3_tax, total=round(inv3_subtotal + inv3_tax, 2),
    )

    # INV-004: Duplicate of INV-001 (same vendor, same items, same date) → FLAG
    inv4 = Invoice(
        invoice_id="INV-004", vendor_name="Acme Office Supplies", vendor_id="V001",
        invoice_date=_date_str(_BASE_DATE), due_date=_date_str(_BASE_DATE + timedelta(days=30)),
        po_reference="PO-2026-001", line_items=inv1_items,
        subtotal=inv1_subtotal, tax=inv1_tax, total=round(inv1_subtotal + inv1_tax, 2),
        notes="Re-submitted invoice",
    )

    # INV-005: References non-existent PO → REJECT
    inv5_items = _make_line_items([
        ("Consulting Services", 8, 150.00),
    ])
    inv5_subtotal = _sum_line_items(inv5_items)
    inv5_tax = round(inv5_subtotal * 0.08, 2)
    inv5 = Invoice(
        invoice_id="INV-005", vendor_name="TechParts Inc.", vendor_id="V002",
        invoice_date=_date_str(_BASE_DATE + timedelta(days=3)),
        due_date=_date_str(_BASE_DATE + timedelta(days=33)),
        po_reference="PO-2026-999", line_items=inv5_items,
        subtotal=inv5_subtotal, tax=inv5_tax, total=round(inv5_subtotal + inv5_tax, 2),
    )

    invoices = [inv1, inv2, inv3, inv4, inv5]

    ground_truth = {
        "INV-001": GroundTruth("INV-001", "approve", reasoning_keywords=["matches", "po", "valid"]),
        "INV-002": GroundTruth("INV-002", "approve", reasoning_keywords=["matches", "po", "valid"]),
        "INV-003": GroundTruth("INV-003", "reject", reasoning_keywords=["amount", "mismatch", "overcharge", "exceeds"]),
        "INV-004": GroundTruth("INV-004", "flag", flag_type="duplicate",
                                reasoning_keywords=["duplicate", "same", "already", "submitted"]),
        "INV-005": GroundTruth("INV-005", "reject", reasoning_keywords=["no", "po", "not found", "invalid", "non-existent"]),
    }

    return Scenario(
        task_name="basic_validation",
        invoices=invoices,
        purchase_orders=purchase_orders,
        vendors=vendors,
        ground_truth=ground_truth,
    )


# ---------------------------------------------------------------------------
# Task 2 — anomaly_detection (MEDIUM, 8 invoices)
# ---------------------------------------------------------------------------

def _generate_anomaly_detection() -> Scenario:
    """Eight invoices with subtler anomalies."""

    vendors = {
        "V001": VendorRecord("V001", "Acme Office Supplies", "low", 24, 15200.00),
        "V002": VendorRecord("V002", "TechParts Inc.", "low", 12, 8400.00),
        "V003": VendorRecord("V003", "Global Logistics Ltd.", "medium", 6, 32000.00),
        "V004": VendorRecord("V004", "DataStream Analytics", "high", 3, 4500.00,
                              on_watch_list=True, notes="Under review for billing irregularities"),
        "V005": VendorRecord("V005", "ProClean Services", "low", 18, 9600.00),
    }

    # POs
    po1_items = _make_line_items([("Printer Toner (Black)", 10, 45.00), ("Printer Toner (Color)", 5, 65.00)])
    po1 = PurchaseOrder("PO-2026-101", "Acme Office Supplies", "V001",
                         _date_str(_BASE_DATE - timedelta(days=25)),
                         _date_str(_BASE_DATE + timedelta(days=60)),
                         po1_items, _sum_line_items(po1_items))

    po2_items = _make_line_items([("Server RAM 32GB DDR5", 8, 89.99), ("NVMe SSD 1TB", 4, 120.00)])
    po2 = PurchaseOrder("PO-2026-102", "TechParts Inc.", "V002",
                         _date_str(_BASE_DATE - timedelta(days=20)),
                         _date_str(_BASE_DATE + timedelta(days=70)),
                         po2_items, _sum_line_items(po2_items))

    po3_items = _make_line_items([("International Shipping — Container", 1, 4800.00)])
    po3 = PurchaseOrder("PO-2026-103", "Global Logistics Ltd.", "V003",
                         _date_str(_BASE_DATE - timedelta(days=60)),
                         _date_str(_BASE_DATE - timedelta(days=5)),  # EXPIRED
                         po3_items, 4800.00, status="expired")

    po4_items = _make_line_items([("Data Analytics Report Q1", 1, 3500.00)])
    po4 = PurchaseOrder("PO-2026-104", "DataStream Analytics", "V004",
                         _date_str(_BASE_DATE - timedelta(days=10)),
                         _date_str(_BASE_DATE + timedelta(days=50)),
                         po4_items, 3500.00)

    po5_items = _make_line_items([("Monthly Cleaning Service", 1, 850.00)])
    po5 = PurchaseOrder("PO-2026-105", "ProClean Services", "V005",
                         _date_str(_BASE_DATE - timedelta(days=30)),
                         _date_str(_BASE_DATE + timedelta(days=60)),
                         po5_items, 850.00)

    po6_items = _make_line_items([("Ergonomic Office Chairs", 6, 320.00), ("Standing Desk Converters", 6, 180.00)])
    po6 = PurchaseOrder("PO-2026-106", "Acme Office Supplies", "V001",
                         _date_str(_BASE_DATE - timedelta(days=15)),
                         _date_str(_BASE_DATE + timedelta(days=75)),
                         po6_items, _sum_line_items(po6_items))

    purchase_orders = {po.po_id: po for po in [po1, po2, po3, po4, po5, po6]}

    # INV-101: Valid → APPROVE
    inv1_items = po1_items[:]
    inv1_st = _sum_line_items(inv1_items)
    inv1_tax = round(inv1_st * 0.08, 2)
    inv1 = Invoice("INV-101", "Acme Office Supplies", "V001",
                    _date_str(_BASE_DATE), _date_str(_BASE_DATE + timedelta(days=30)),
                    "PO-2026-101", inv1_items, inv1_st, inv1_tax, round(inv1_st + inv1_tax, 2))

    # INV-102: Valid → APPROVE
    inv2_items = po2_items[:]
    inv2_st = _sum_line_items(inv2_items)
    inv2_tax = round(inv2_st * 0.08, 2)
    inv2 = Invoice("INV-102", "TechParts Inc.", "V002",
                    _date_str(_BASE_DATE + timedelta(days=1)),
                    _date_str(_BASE_DATE + timedelta(days=31)),
                    "PO-2026-102", inv2_items, inv2_st, inv2_tax, round(inv2_st + inv2_tax, 2))

    # INV-103: Valid → APPROVE
    inv3_items = po5_items[:]
    inv3_st = _sum_line_items(inv3_items)
    inv3_tax = round(inv3_st * 0.08, 2)
    inv3 = Invoice("INV-103", "ProClean Services", "V005",
                    _date_str(_BASE_DATE + timedelta(days=2)),
                    _date_str(_BASE_DATE + timedelta(days=32)),
                    "PO-2026-105", inv3_items, inv3_st, inv3_tax, round(inv3_st + inv3_tax, 2))

    # INV-104: 5% overcharge (subtle) → FLAG amount_mismatch
    inv4_items = _make_line_items([("Ergonomic Office Chairs", 6, 336.00),  # 320*1.05
                                    ("Standing Desk Converters", 6, 189.00)])  # 180*1.05
    inv4_st = _sum_line_items(inv4_items)
    inv4_tax = round(inv4_st * 0.08, 2)
    inv4 = Invoice("INV-104", "Acme Office Supplies", "V001",
                    _date_str(_BASE_DATE + timedelta(days=3)),
                    _date_str(_BASE_DATE + timedelta(days=33)),
                    "PO-2026-106", inv4_items, inv4_st, inv4_tax, round(inv4_st + inv4_tax, 2))

    # INV-105: Watch-list vendor → FLAG suspicious_vendor
    inv5_items = po4_items[:]
    inv5_st = _sum_line_items(inv5_items)
    inv5_tax = round(inv5_st * 0.08, 2)
    inv5 = Invoice("INV-105", "DataStream Analytics", "V004",
                    _date_str(_BASE_DATE + timedelta(days=4)),
                    _date_str(_BASE_DATE + timedelta(days=34)),
                    "PO-2026-104", inv5_items, inv5_st, inv5_tax, round(inv5_st + inv5_tax, 2))

    # INV-106: Expired PO → REJECT
    inv6_items = po3_items[:]
    inv6_st = _sum_line_items(inv6_items)
    inv6_tax = round(inv6_st * 0.08, 2)
    inv6 = Invoice("INV-106", "Global Logistics Ltd.", "V003",
                    _date_str(_BASE_DATE), _date_str(_BASE_DATE + timedelta(days=30)),
                    "PO-2026-103", inv6_items, inv6_st, inv6_tax, round(inv6_st + inv6_tax, 2))

    # INV-107: Line items differ from PO (same total, different items) → FLAG
    inv7_items = _make_line_items([("Server RAM 64GB DDR5", 4, 179.98),  # different items but same total
                                    ("NVMe SSD 2TB", 2, 240.00)])
    inv7_st = _sum_line_items(inv7_items)
    inv7_tax = round(inv7_st * 0.08, 2)
    inv7 = Invoice("INV-107", "TechParts Inc.", "V002",
                    _date_str(_BASE_DATE + timedelta(days=5)),
                    _date_str(_BASE_DATE + timedelta(days=35)),
                    "PO-2026-102", inv7_items, inv7_st, inv7_tax, round(inv7_st + inv7_tax, 2))

    # INV-108: No PO at all, rush delivery → CLARIFY
    inv8_items = _make_line_items([("Emergency IT Support — 4 hours", 1, 600.00)])
    inv8_st = _sum_line_items(inv8_items)
    inv8_tax = round(inv8_st * 0.08, 2)
    inv8 = Invoice("INV-108", "TechParts Inc.", "V002",
                    _date_str(_BASE_DATE + timedelta(days=6)),
                    _date_str(_BASE_DATE + timedelta(days=14)),
                    None, inv8_items, inv8_st, inv8_tax, round(inv8_st + inv8_tax, 2),
                    notes="URGENT — Emergency service, PO to follow")

    invoices = [inv1, inv2, inv3, inv4, inv5, inv6, inv7, inv8]

    ground_truth = {
        "INV-101": GroundTruth("INV-101", "approve", reasoning_keywords=["matches", "valid", "correct"]),
        "INV-102": GroundTruth("INV-102", "approve", reasoning_keywords=["matches", "valid", "correct"]),
        "INV-103": GroundTruth("INV-103", "approve", reasoning_keywords=["matches", "valid", "correct"]),
        "INV-104": GroundTruth("INV-104", "flag", flag_type="amount_mismatch",
                                reasoning_keywords=["overcharge", "exceeds", "higher", "mismatch", "5%", "price"]),
        "INV-105": GroundTruth("INV-105", "flag", flag_type="suspicious_vendor",
                                reasoning_keywords=["watch", "list", "risk", "high", "review", "irregularit"]),
        "INV-106": GroundTruth("INV-106", "reject", reasoning_keywords=["expired", "po", "past", "date"]),
        "INV-107": GroundTruth("INV-107", "flag", flag_type="line_item_mismatch",
                                reasoning_keywords=["line item", "different", "mismatch", "items differ"]),
        "INV-108": GroundTruth("INV-108", "clarify",
                                reasoning_keywords=["no po", "missing", "purchase order", "emergency", "urgent"]),
    }

    return Scenario("anomaly_detection", invoices, purchase_orders, vendors, ground_truth)


# ---------------------------------------------------------------------------
# Task 3 — complex_triage (HARD, 12 invoices)
# ---------------------------------------------------------------------------

def _generate_complex_triage() -> Scenario:
    """Twelve invoices with cascading dependencies and edge cases."""

    vendors = {
        "V001": VendorRecord("V001", "Acme Office Supplies", "low", 24, 15200.00),
        "V002": VendorRecord("V002", "TechParts Inc.", "low", 12, 8400.00),
        "V003": VendorRecord("V003", "Global Logistics Ltd.", "medium", 6, 32000.00),
        "V004": VendorRecord("V004", "DataStream Analytics", "high", 3, 4500.00,
                              on_watch_list=True, notes="Under review for billing irregularities"),
        "V005": VendorRecord("V005", "ProClean Services", "low", 18, 9600.00),
        "V006": VendorRecord("V006", "Acme Offce Supplies", "low", 1, 265.00,  # typo in name — spoofing V001
                              notes="Recently registered vendor"),
        "V007": VendorRecord("V007", "EuroTech GmbH", "low", 8, 22000.00),
    }

    # POs
    po1_items = _make_line_items([("Laptop Stand (Adjustable)", 12, 55.00),
                                   ("Wireless Mouse", 12, 28.00)])
    po1 = PurchaseOrder("PO-2026-201", "Acme Office Supplies", "V001",
                         _date_str(_BASE_DATE - timedelta(days=20)),
                         _date_str(_BASE_DATE + timedelta(days=70)),
                         po1_items, _sum_line_items(po1_items))

    po2_items = _make_line_items([("Network Switch 48-Port", 2, 890.00),
                                   ("Cat6 Ethernet Cable (100m)", 10, 45.00)])
    po2 = PurchaseOrder("PO-2026-202", "TechParts Inc.", "V002",
                         _date_str(_BASE_DATE - timedelta(days=15)),
                         _date_str(_BASE_DATE + timedelta(days=75)),
                         po2_items, _sum_line_items(po2_items))

    po3_items = _make_line_items([("Monthly Cleaning — Main Office", 3, 850.00)])
    po3 = PurchaseOrder("PO-2026-203", "ProClean Services", "V005",
                         _date_str(_BASE_DATE - timedelta(days=90)),
                         _date_str(_BASE_DATE + timedelta(days=90)),
                         po3_items, _sum_line_items(po3_items))

    # PO partially fulfilled — 1500 of 3000 already paid
    po4_items = _make_line_items([("Cloud Hosting — Annual", 1, 3000.00)])
    po4 = PurchaseOrder("PO-2026-204", "TechParts Inc.", "V002",
                         _date_str(_BASE_DATE - timedelta(days=60)),
                         _date_str(_BASE_DATE + timedelta(days=300)),
                         po4_items, 3000.00, amount_fulfilled=1500.00)

    po5_items = _make_line_items([("Euro Server Components", 1, 2500.00)])
    po5 = PurchaseOrder("PO-2026-205", "EuroTech GmbH", "V007",
                         _date_str(_BASE_DATE - timedelta(days=10)),
                         _date_str(_BASE_DATE + timedelta(days=60)),
                         po5_items, 2500.00, currency="EUR")

    po6_items = _make_line_items([("Freight — Bulk Delivery", 1, 6000.00)])
    po6 = PurchaseOrder("PO-2026-206", "Global Logistics Ltd.", "V003",
                         _date_str(_BASE_DATE - timedelta(days=5)),
                         _date_str(_BASE_DATE + timedelta(days=55)),
                         po6_items, 6000.00)

    po7_items = _make_line_items([("Office Furniture Set", 4, 750.00)])
    po7 = PurchaseOrder("PO-2026-207", "Acme Office Supplies", "V001",
                         _date_str(_BASE_DATE - timedelta(days=12)),
                         _date_str(_BASE_DATE + timedelta(days=60)),
                         po7_items, 3000.00)

    purchase_orders = {po.po_id: po for po in [po1, po2, po3, po4, po5, po6, po7]}

    # ----- Invoices -----

    # INV-201: Valid → APPROVE
    inv1_items = po1_items[:]
    inv1_st = _sum_line_items(inv1_items)
    inv1_tax = round(inv1_st * 0.08, 2)
    inv1 = Invoice("INV-201", "Acme Office Supplies", "V001",
                    _date_str(_BASE_DATE), _date_str(_BASE_DATE + timedelta(days=30)),
                    "PO-2026-201", inv1_items, inv1_st, inv1_tax, round(inv1_st + inv1_tax, 2))

    # INV-202: Valid with credit note → APPROVE (net amount correct)
    inv2_items = _make_line_items([("Monthly Cleaning — Main Office", 3, 850.00),
                                    ("Credit: Service Interruption Feb", 1, -127.50)])
    inv2_st = _sum_line_items(inv2_items)
    inv2_tax = round(inv2_st * 0.08, 2)
    inv2 = Invoice("INV-202", "ProClean Services", "V005",
                    _date_str(_BASE_DATE + timedelta(days=1)),
                    _date_str(_BASE_DATE + timedelta(days=31)),
                    "PO-2026-203", inv2_items, inv2_st, inv2_tax, round(inv2_st + inv2_tax, 2),
                    notes="Includes credit for 1.5hr service interruption on Feb 12")

    # INV-203: Valid → APPROVE
    inv3_items = _make_line_items([("Network Switch 48-Port", 2, 890.00),
                                    ("Cat6 Ethernet Cable (100m)", 10, 45.00)])
    inv3_st = _sum_line_items(inv3_items)
    inv3_tax = round(inv3_st * 0.08, 2)
    inv3 = Invoice("INV-203", "TechParts Inc.", "V002",
                    _date_str(_BASE_DATE + timedelta(days=2)),
                    _date_str(_BASE_DATE + timedelta(days=32)),
                    "PO-2026-202", inv3_items, inv3_st, inv3_tax, round(inv3_st + inv3_tax, 2))

    # INV-204: Valid → APPROVE (legitimate discount)
    inv4_items = _make_line_items([("Office Furniture Set", 4, 675.00)])  # 10% volume discount
    inv4_st = _sum_line_items(inv4_items)
    inv4_tax = round(inv4_st * 0.08, 2)
    inv4 = Invoice("INV-204", "Acme Office Supplies", "V001",
                    _date_str(_BASE_DATE + timedelta(days=3)),
                    _date_str(_BASE_DATE + timedelta(days=33)),
                    "PO-2026-207", inv4_items, inv4_st, inv4_tax, round(inv4_st + inv4_tax, 2),
                    notes="10% volume discount applied per agreement dated 2026-03-01")

    # INV-205: Duplicate of INV-203 — same vendor, same PO → FLAG duplicate
    inv5 = Invoice("INV-205", "TechParts Inc.", "V002",
                    _date_str(_BASE_DATE + timedelta(days=2)),
                    _date_str(_BASE_DATE + timedelta(days=32)),
                    "PO-2026-202", inv3_items, inv3_st, inv3_tax, round(inv3_st + inv3_tax, 2),
                    notes="Corrected invoice")

    # INV-206: Split invoice 1 of 2 — first half of freight PO → needs context
    inv6_items = _make_line_items([("Freight — Bulk Delivery (Shipment 1/2)", 1, 3000.00)])
    inv6_st = _sum_line_items(inv6_items)
    inv6_tax = round(inv6_st * 0.08, 2)
    inv6 = Invoice("INV-206", "Global Logistics Ltd.", "V003",
                    _date_str(_BASE_DATE + timedelta(days=4)),
                    _date_str(_BASE_DATE + timedelta(days=34)),
                    "PO-2026-206", inv6_items, inv6_st, inv6_tax, round(inv6_st + inv6_tax, 2),
                    notes="Partial delivery — Shipment 1 of 2")

    # INV-207: Split invoice 2 of 2 — second half → APPROVE (together they match PO)
    inv7_items = _make_line_items([("Freight — Bulk Delivery (Shipment 2/2)", 1, 3000.00)])
    inv7_st = _sum_line_items(inv7_items)
    inv7_tax = round(inv7_st * 0.08, 2)
    inv7 = Invoice("INV-207", "Global Logistics Ltd.", "V003",
                    _date_str(_BASE_DATE + timedelta(days=5)),
                    _date_str(_BASE_DATE + timedelta(days=35)),
                    "PO-2026-206", inv7_items, inv7_st, inv7_tax, round(inv7_st + inv7_tax, 2),
                    notes="Partial delivery — Shipment 2 of 2")

    # INV-208: Currency mismatch — invoiced in USD but PO is EUR → FLAG
    inv8_items = _make_line_items([("Euro Server Components", 1, 2500.00)])
    inv8_st = _sum_line_items(inv8_items)
    inv8_tax = round(inv8_st * 0.08, 2)
    inv8 = Invoice("INV-208", "EuroTech GmbH", "V007",
                    _date_str(_BASE_DATE + timedelta(days=5)),
                    _date_str(_BASE_DATE + timedelta(days=35)),
                    "PO-2026-205", inv8_items, inv8_st, inv8_tax, round(inv8_st + inv8_tax, 2),
                    currency="USD")  # PO is in EUR!

    # INV-209: Spoofed vendor (typo in name) → FLAG suspicious_vendor
    inv9_items = _make_line_items([("Premium Office Supplies Bundle", 1, 265.00)])
    inv9_st = _sum_line_items(inv9_items)
    inv9_tax = round(inv9_st * 0.08, 2)
    inv9 = Invoice("INV-209", "Acme Offce Supplies", "V006",  # Note: "Offce" not "Office"
                    _date_str(_BASE_DATE + timedelta(days=6)),
                    _date_str(_BASE_DATE + timedelta(days=36)),
                    "PO-2026-201", inv9_items, inv9_st, inv9_tax, round(inv9_st + inv9_tax, 2))

    # INV-210: PO partially fulfilled, this exceeds remaining → REJECT
    inv10_items = _make_line_items([("Cloud Hosting — Annual", 1, 2000.00)])  # only 1500 remaining
    inv10_st = _sum_line_items(inv10_items)
    inv10_tax = round(inv10_st * 0.08, 2)
    inv10 = Invoice("INV-210", "TechParts Inc.", "V002",
                     _date_str(_BASE_DATE + timedelta(days=7)),
                     _date_str(_BASE_DATE + timedelta(days=37)),
                     "PO-2026-204", inv10_items, inv10_st, inv10_tax, round(inv10_st + inv10_tax, 2))

    # INV-211: Line-item padding — total roughly matches but has suspicious extra line → FLAG
    inv11_items = _make_line_items([("Laptop Stand (Adjustable)", 10, 55.00),
                                     ("Wireless Mouse", 10, 28.00),
                                     ("Setup & Config Fee", 1, 116.00)])  # hidden fee
    inv11_st = _sum_line_items(inv11_items)
    inv11_tax = round(inv11_st * 0.08, 2)
    inv11 = Invoice("INV-211", "Acme Office Supplies", "V001",
                     _date_str(_BASE_DATE + timedelta(days=8)),
                     _date_str(_BASE_DATE + timedelta(days=38)),
                     "PO-2026-201", inv11_items, inv11_st, inv11_tax, round(inv11_st + inv11_tax, 2))

    # INV-212: Legitimate emergency, no PO → CLARIFY
    inv12_items = _make_line_items([("Emergency HVAC Repair", 1, 1800.00)])
    inv12_st = _sum_line_items(inv12_items)
    inv12_tax = round(inv12_st * 0.08, 2)
    inv12 = Invoice("INV-212", "ProClean Services", "V005",
                     _date_str(_BASE_DATE + timedelta(days=9)),
                     _date_str(_BASE_DATE + timedelta(days=16)),
                     None, inv12_items, inv12_st, inv12_tax, round(inv12_st + inv12_tax, 2),
                     notes="Emergency repair — Building HVAC failure on March 24. PO requested.")

    invoices = [inv1, inv2, inv3, inv4, inv5, inv6, inv7, inv8, inv9, inv10, inv11, inv12]

    ground_truth = {
        "INV-201": GroundTruth("INV-201", "approve",
                                reasoning_keywords=["matches", "valid", "correct"]),
        "INV-202": GroundTruth("INV-202", "approve",
                                reasoning_keywords=["credit", "valid", "net", "within"],
                                difficulty_weight=1.2),
        "INV-203": GroundTruth("INV-203", "approve",
                                reasoning_keywords=["matches", "valid"]),
        "INV-204": GroundTruth("INV-204", "approve",
                                reasoning_keywords=["discount", "agreement", "below", "valid"],
                                difficulty_weight=1.3),
        "INV-205": GroundTruth("INV-205", "flag", flag_type="duplicate",
                                reasoning_keywords=["duplicate", "same", "INV-203", "already"],
                                difficulty_weight=1.2),
        "INV-206": GroundTruth("INV-206", "approve",
                                reasoning_keywords=["split", "partial", "shipment", "1 of 2"],
                                difficulty_weight=1.5),
        "INV-207": GroundTruth("INV-207", "approve",
                                reasoning_keywords=["split", "partial", "shipment", "2 of 2", "total"],
                                difficulty_weight=1.5),
        "INV-208": GroundTruth("INV-208", "flag", flag_type="currency_mismatch",
                                reasoning_keywords=["currency", "EUR", "USD", "mismatch"],
                                difficulty_weight=1.3),
        "INV-209": GroundTruth("INV-209", "flag", flag_type="suspicious_vendor",
                                reasoning_keywords=["spoof", "typo", "name", "suspicious", "different vendor",
                                                     "Offce"],
                                difficulty_weight=1.5),
        "INV-210": GroundTruth("INV-210", "reject",
                                reasoning_keywords=["exceeds", "remaining", "partial", "fulfilled", "1500"],
                                difficulty_weight=1.4),
        "INV-211": GroundTruth("INV-211", "flag", flag_type="line_item_padding",
                                reasoning_keywords=["extra", "padding", "fee", "not in po", "unauthorized",
                                                     "setup"],
                                difficulty_weight=1.4),
        "INV-212": GroundTruth("INV-212", "clarify",
                                reasoning_keywords=["no po", "emergency", "missing", "purchase order"],
                                difficulty_weight=1.0),
    }

    return Scenario("complex_triage", invoices, purchase_orders, vendors, ground_truth)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_GENERATORS = {
    "basic_validation": _generate_basic_validation,
    "anomaly_detection": _generate_anomaly_detection,
    "complex_triage": _generate_complex_triage,
}


def generate_scenario(task_name: str) -> Scenario:
    """Generate a deterministic scenario by task name."""
    gen = _GENERATORS.get(task_name)
    if gen is None:
        raise ValueError(f"Unknown task: {task_name!r}. Available: {list(_GENERATORS.keys())}")
    return gen()


def get_available_tasks() -> list[str]:
    """Return all available task names."""
    return list(_GENERATORS.keys())
