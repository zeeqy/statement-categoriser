"""Merchant catalogue for synthetic Malaysian bank transactions.

Each entry: (merchant key, category, direction, (min RM, max RM), description templates).
Templates use placeholders filled by the generator:
  {ref}  random reference code      {loc}  Malaysian town
  {name} random person name         {co}   employer company name
Some merchants are deliberately ambiguous (GRAB food vs ride, SHOPEE vs SHOPEEPAY)
so the models have to learn more than a single keyword.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Merchant:
    key: str
    category: str
    direction: str  # "DR" money out, "CR" money in
    amount: tuple[float, float]
    templates: tuple[str, ...]
    weight: float = 1.0  # relative frequency per month


LOCATIONS = (
    "SHAH ALAM",
    "PETALING JAYA",
    "KUALA LUMPUR",
    "SUBANG JAYA",
    "KLANG",
    "PUCHONG",
    "CYBERJAYA",
    "BANGI",
    "SETIA ALAM",
    "AMPANG",
    "CHERAS",
    "KAJANG",
)
NAMES = (
    "AHMAD FAIZ BIN ROSLAN",
    "NUR AISYAH BT KAMAL",
    "TAN WEI MING",
    "LIM SU YIN",
    "MUHAMMAD HAZIQ",
    "SITI NURHALIZA BT OMAR",
    "RAJESH A/L KUMAR",
    "WONG KAH HOE",
    "NURUL IZZAH",
    "AMIRUL HAKIM",
    "CHONG MEI LING",
    "DANIEL ISKANDAR",
)
COMPANIES = ("TECHNOVA SDN BHD", "MAJU DIGITAL SDN BHD", "KL FINTECH SOLUTIONS SDN BHD")

M = Merchant
MERCHANTS: tuple[Merchant, ...] = (
    # food
    M(
        "grabfood",
        "food",
        "DR",
        (12, 45),
        ("POS PURCHASE GRABFOOD {ref} {loc}", "GRAB* FOOD-{ref}", "DEBIT CARD GRABFOOD KL"),
    ),
    M(
        "foodpanda",
        "food",
        "DR",
        (15, 50),
        ("FOODPANDA MALAYSIA {ref}", "POS PURCHASE FOODPANDA* {ref}"),
    ),
    M(
        "mcd",
        "food",
        "DR",
        (9, 30),
        ("MCDONALDS {loc} {ref}", "POS MCD {loc}", "GERBANG ALAF MCDONALDS"),
    ),
    M("kfc", "food", "DR", (10, 35), ("KFC {loc} {ref}", "POS PURCHASE KFC HOLDINGS")),
    M(
        "mamak",
        "food",
        "DR",
        (6, 20),
        (
            "RESTORAN NASI KANDAR PELITA {loc}",
            "RESTORAN MAMAK BISTRO {loc}",
            "REST SRI ANANDA {loc}",
        ),
    ),
    M("tealive", "food", "DR", (7, 16), ("TEALIVE {loc}", "LOOB HOLDING TEALIVE {ref}")),
    M("zus", "food", "DR", (8, 18), ("ZUS COFFEE {loc}", "ZUSCOFFEE* {ref}")),
    M("starbucks", "food", "DR", (14, 28), ("STARBUCKS {loc}", "BERJAYA STARBUCKS {ref}")),
    # groceries
    M(
        "99speedmart",
        "groceries",
        "DR",
        (8, 60),
        ("99 SPEEDMART {loc}", "POS 99SPEEDMART-{ref}", "99 SPEED MART S/B {loc}"),
        1.5,
    ),
    M("mydin", "groceries", "DR", (30, 180), ("MYDIN {loc}", "MYDIN MOHAMED HOLDINGS {ref}")),
    M("lotuss", "groceries", "DR", (40, 220), ("LOTUS'S {loc}", "LOTUSS STORES MY {ref}")),
    M("jayagrocer", "groceries", "DR", (35, 200), ("JAYA GROCER {loc}", "JAYAGROCER* {ref}")),
    M("aeon", "groceries", "DR", (40, 250), ("AEON BIG {loc}", "AEON CO (M) BHD {loc}")),
    # transport
    M(
        "grabride",
        "transport",
        "DR",
        (8, 40),
        ("GRAB* RIDE-{ref}", "POS PURCHASE GRAB {ref} {loc}", "GRABCAR {ref}"),
    ),
    M(
        "petronas",
        "transport",
        "DR",
        (30, 90),
        ("PETRONAS {loc}", "PETRONAS DAGANGAN {ref}", "POS PETRONAS STN {loc}"),
        1.2,
    ),
    M("shell", "transport", "DR", (30, 90), ("SHELL {loc} {ref}", "SHELL MALAYSIA TRADING")),
    M("rapidkl", "transport", "DR", (5, 50), ("RAPIDKL {ref}", "PRASARANA TOUCHNGO {ref}")),
    M("tolltng", "transport", "DR", (20, 80), ("TNG RFID TOLL {ref}", "PLUS TOLL {ref}")),
    M("parking", "transport", "DR", (2, 15), ("FLEXIPARKING {ref}", "MBSA PARKING {ref}")),
    # shopping
    M(
        "shopee",
        "shopping",
        "DR",
        (15, 250),
        ("SHOPEE MALAYSIA {ref}", "POS PURCHASE SHOPEE {ref}", "SHOPEE* ORDER {ref}"),
        1.3,
    ),
    M("lazada", "shopping", "DR", (15, 300), ("LAZADA MY {ref}", "LAZADA* {ref}")),
    M("uniqlo", "shopping", "DR", (50, 250), ("UNIQLO {loc}", "UNIQLO (MALAYSIA) {ref}")),
    M("mrdiy", "shopping", "DR", (5, 80), ("MR DIY {loc}", "MR. D.I.Y. {ref}")),
    M("zalora", "shopping", "DR", (40, 220), ("ZALORA MALAYSIA {ref}",)),
    # bills
    M("tnb", "bills", "DR", (60, 220), ("TNB BILL {ref}", "JOMPAY TENAGA NASIONAL {ref}"), 0.25),
    M(
        "airselangor",
        "bills",
        "DR",
        (15, 45),
        ("AIR SELANGOR {ref}", "JOMPAY PENGURUSAN AIR {ref}"),
        0.25,
    ),
    M("unifi", "bills", "DR", (99, 149), ("UNIFI {ref}", "TM TECHNOLOGY UNIFI {ref}"), 0.25),
    M("maxis", "bills", "DR", (40, 120), ("MAXIS POSTPAID {ref}", "MAXIS BROADBAND {ref}"), 0.25),
    M("celcom", "bills", "DR", (30, 100), ("CELCOMDIGI {ref}", "CELCOM DIGI POSTPAID {ref}"), 0.25),
    M(
        "insurance",
        "bills",
        "DR",
        (150, 300),
        ("AIA BHD PREMIUM {ref}", "PRUDENTIAL BSN TAKAFUL"),
        0.25,
    ),
    # transfers (own e-wallet top-ups and money to people)
    M(
        "tngreload",
        "transfers",
        "DR",
        (20, 150),
        ("TNG EWALLET RELOAD {ref}", "TOUCH N GO EWALLET {ref}", "TNG DIGITAL RELOAD"),
        1.2,
    ),
    M("shopeepay", "transfers", "DR", (20, 100), ("SHOPEEPAY TOPUP {ref}", "SPAY RELOAD {ref}")),
    M(
        "duitnow_out",
        "transfers",
        "DR",
        (10, 500),
        ("DUITNOW TRF TO {name}", "DUITNOW QR {name} {ref}", "IBG TRF {name}"),
        1.5,
    ),
    M(
        "duitnow_in",
        "transfers",
        "CR",
        (10, 300),
        ("DUITNOW TRF FR {name}", "IBG CREDIT FR {name}", "INSTANT TRF FR {name}"),
        0.7,
    ),
    # income
    M(
        "salary",
        "income",
        "CR",
        (4200, 4200),
        ("SALARY {co}", "IBG CREDIT SALARY {co}", "PAYROLL {co}"),
        0.0,
    ),
    M("bonus", "income", "CR", (500, 2000), ("BONUS {co}", "INCENTIVE PAYMENT {co}"), 0.05),
    M(
        "interest",
        "income",
        "CR",
        (0.5, 6),
        ("PROFIT PAID", "INTEREST CREDIT", "HIBAH CREDIT"),
        0.0,
    ),
    M("lhdn", "income", "CR", (100, 900), ("LHDN TAX REFUND {ref}",), 0.05),
    # entertainment
    M("netflix", "entertainment", "DR", (55, 55), ("NETFLIX.COM", "NETFLIX {ref}"), 0.0),
    M("spotify", "entertainment", "DR", (16, 16), ("SPOTIFY P{ref}", "SPOTIFY AB"), 0.0),
    M("gsc", "entertainment", "DR", (18, 60), ("GSC {loc}", "GOLDEN SCREEN CINEMAS {ref}")),
    M("tgv", "entertainment", "DR", (18, 60), ("TGV CINEMAS {loc}", "TGV* {ref}")),
    M("steam", "entertainment", "DR", (10, 120), ("STEAMGAMES.COM {ref}", "STEAM PURCHASE")),
    M("roblox", "entertainment", "DR", (5, 50), ("ROBLOX CORP {ref}", "ROBLOX.COM")),
    # health
    M("watsons", "health", "DR", (10, 90), ("WATSONS {loc}", "WATSON'S PERSONAL CARE {ref}")),
    M("guardian", "health", "DR", (10, 90), ("GUARDIAN {loc}", "GUARDIAN HEALTH & BEAUTY")),
    M("klinik", "health", "DR", (30, 150), ("KLINIK MEDIVIRON {loc}", "KLINIK KESIHATAN {loc}")),
    M("gym", "health", "DR", (99, 99), ("ANYTIME FITNESS {loc}", "FITNESS FIRST {ref}"), 0.0),
    # education
    M(
        "uitm",
        "education",
        "DR",
        (300, 900),
        ("UITM YURAN {ref}", "UNIVERSITI TEKNOLOGI MARA"),
        0.04,
    ),
    M("ptptn", "education", "DR", (150, 150), ("PTPTN REPAYMENT {ref}", "JOMPAY PTPTN {ref}"), 0.0),
    M("udemy", "education", "DR", (25, 80), ("UDEMY {ref}", "UDEMY.COM ONLINE COURSE")),
    M("popular", "education", "DR", (15, 90), ("POPULAR BOOK {loc}", "MPH BOOKSTORES {loc}")),
    # other
    M("atm", "other", "DR", (50, 300), ("ATM WITHDRAWAL {loc}", "CASH WDL ATM {ref}"), 0.8),
    M("fee", "other", "DR", (0.5, 12), ("SERVICE CHARGE", "IBG FEE", "CARD ANNUAL FEE"), 0.3),
    M("zakat", "other", "DR", (50, 200), ("LEMBAGA ZAKAT SELANGOR {ref}",), 0.1),
    M("misc", "other", "DR", (5, 120), ("POS PURCHASE {ref} {loc}", "DEBIT CARD TXN {ref}"), 0.4),
)

# Fixed monthly items: (merchant key, day of month)
MONTHLY = (
    ("salary", 25),
    ("interest", 28),
    ("netflix", 3),
    ("spotify", 5),
    ("gym", 1),
    ("ptptn", 10),
)

BY_KEY = {m.key: m for m in MERCHANTS}
