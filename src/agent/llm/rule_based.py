"""Offline planner: a deterministic "model" that plans tool calls without any LLM.

It lets the whole project run, be tested and be evaluated with no API key and
no cost. It reads the question, picks a plan (which tools, in which order, with
which arguments), and writes the final answer only from tool results.

It speaks the same interface as ClaudeModel: given the transcript, return the
next tool call or the final text. Plans are Python generators: each `yield`
is one tool call, and the tool's result is sent back into the generator.
On each turn the generator is replayed with the results so far, so the
planner itself holds no state between turns.

What it understands is limited to the question shapes listed in the README;
anything else gets a polite "I can't help with that" instead of a guess.
Claude mode removes that limit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Generator

from ..config import Settings
from .base import ModelTurn, ToolCall, ToolResult, Transcript

YEAR = 2026
MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sept": 9, "sep": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
MONTH_NAMES = ["", "January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10}
CATEGORY_SYNONYMS = {
    "Electronics": ["electronics", "electronic", "gadgets", "tech"],
    "Home & Kitchen": ["home & kitchen", "home and kitchen", "kitchen", "home appliances", "appliances"],
    "Fashion": ["fashion", "clothes", "clothing", "apparel"],
    "Beauty": ["beauty", "cosmetics", "skincare", "skin care"],
    "Sports": ["sports", "sport", "fitness"],
}
COUNTRY_SYNONYMS = {
    "Egypt": ["egypt", "egyptian"],
    "UAE": ["uae", "emirates", "united arab emirates"],
    "Saudi Arabia": ["saudi arabia", "saudi", "ksa"],
    "UK": ["uk", "united kingdom", "britain", "england"],
    "USA": ["usa", "united states", "america", "the us"],
}
GENERIC_WORDS = {"smart", "light", "basic", "classic", "daily", "thick", "steel", "mini", "slim", "pro", "set",
                 "fast", "portable", "electric", "wireless", "cotton", "winter", "canvas", "leather"}
PLURAL = {"product": "products", "category": "categories", "city": "cities", "country": "countries",
          "month": "months", "customer": "customers"}
NET = "o.status NOT IN ('cancelled','returned')"

Plan = Generator[ToolCall, ToolResult, str]


# ----------------------------------------------------------------- formatting
def money(v) -> str:
    v = float(v or 0)
    return f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"


def fmt(metric: str, v) -> str:
    if v is None:
        return "no data"
    if metric in ("revenue", "aov", "price"):
        return money(v)
    if metric in ("return_rate", "cancel_rate"):
        return f"{v}%"
    if metric == "delivery_days":
        return f"{v} days"
    return f"{int(v):,}" if float(v).is_integer() else f"{v:,}"


METRIC_LABEL = {
    "revenue": "revenue", "units": "units sold", "orders": "orders", "aov": "average order value",
    "customers": "customers who ordered", "new_customers": "new customers", "return_rate": "return rate",
    "cancel_rate": "cancellation rate", "delivery_days": "average delivery time", "products": "products",
    "price": "price",
}


def _q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


# ----------------------------------------------------------------- parsing
@dataclass
class Period:
    label: str
    start: str
    end: str  # exclusive


@dataclass
class Spec:
    metric: str
    group: str | None = None
    top_n: int | None = None
    ascending: bool = False
    periods: list[Period] = field(default_factory=list)
    category: str | None = None
    product: str | None = None
    city: str | None = None
    country: str | None = None
    status: str | None = None
    compare: bool = False
    share: bool = False
    raw: str = ""


def _month_period(m: int) -> Period:
    end = f"{YEAR}-{m + 1:02d}-01" if m < 12 else f"{YEAR + 1}-01-01"
    return Period(f"{MONTH_NAMES[m]} {YEAR}", f"{YEAR}-{m:02d}-01", end)


def _quarter_period(q: int) -> Period:
    s, e = 3 * q - 2, 3 * q + 1
    end = f"{YEAR}-{e:02d}-01" if e <= 12 else f"{YEAR + 1}-01-01"
    return Period(f"Q{q} {YEAR}", f"{YEAR}-{s:02d}-01", end)


FULL_YEAR = Period(f"{YEAR}", f"{YEAR}-01-01", f"{YEAR + 1}-01-01")


def find_periods(text: str, today: date) -> tuple[list[Period], list[int]]:
    """Return periods in the order they appear, plus their positions."""
    found: list[tuple[int, Period]] = []
    for m in re.finditer(r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b", text):
        word = m.group(1)
        if word == "may":
            before, after = text[max(0, m.start() - 12): m.start()], text[m.end(): m.end() + 8]
            if not (re.search(r"(in|of|for|during|vs|and|to|from|between|,)\s*$", before) or re.match(r"\s*(2026|vs|and|to|,|\?|$)", after)):
                continue
        if word == "mar" and re.match(r"ch", text[m.end():m.end() + 2]):
            continue
        found.append((m.start(), _month_period(MONTHS[word])))
    for m in re.finditer(r"\bq([1-4])\b|\b(first|second|third|fourth) quarter\b", text):
        q = int(m.group(1)) if m.group(1) else ["first", "second", "third", "fourth"].index(m.group(2)) + 1
        found.append((m.start(), _quarter_period(q)))
    for m in re.finditer(r"\b(first half|h1|second half|h2)\b", text):
        first = m.group(1) in ("first half", "h1")
        found.append((m.start(), Period(f"{'H1' if first else 'H2'} {YEAR}", f"{YEAR}-01-01" if first else f"{YEAR}-07-01",
                                        f"{YEAR}-07-01" if first else f"{YEAR + 1}-01-01")))
    m = re.search(r"\blast month\b", text)
    if m:
        lm = today.month - 1 or 12
        found.append((m.start(), _month_period(lm)))
    m = re.search(r"\bthis month\b", text)
    if m:
        found.append((m.start(), _month_period(today.month)))
    m = re.search(r"\bblack friday\b", text)
    if m:
        found.append((m.start(), Period("Black Friday sale (Nov 20-30)", f"{YEAR}-11-20", f"{YEAR}-12-01")))
    found.sort(key=lambda x: x[0])
    return [p for _, p in found], [pos for pos, _ in found]


class Catalog:
    def __init__(self, products: list[tuple[str, str]], cities: list[str]):
        self.products = products
        self.cities = cities
        word_count: dict[str, int] = {}
        self.core: dict[str, list[str]] = {}
        for name, _ in products:
            words = [w for w in re.findall(r"[a-z][a-z\-]+", name.lower()) if len(w) > 2]
            self.core[name] = words
            for w in set(words):
                word_count[w] = word_count.get(w, 0) + 1
        self.unique = {w for w, c in word_count.items() if c == 1 and w not in GENERIC_WORDS and len(w) >= 5}

    def find_product(self, text: str) -> str | None:
        tokens = set(re.findall(r"[a-z][a-z\-]+", text))
        tokens |= {t[:-1] for t in tokens if t.endswith("s")}  # "headphones" -> also "headphone"
        best, best_score = None, 0
        for name, words in self.core.items():
            matched = [w for w in words if w in tokens or (w.endswith("s") and w[:-1] in tokens)]
            score = len(matched)
            ok = score >= 2 or (score == 1 and matched[0] in self.unique)
            if ok and score > best_score:
                best, best_score = name, score
        return best


def detect_metric(t: str) -> str | None:
    if re.search(r"return rate|rate of returns?|percent(age)? of (orders )?(were |got )?returned", t):
        return "return_rate"
    if re.search(r"cancell?ation rate|cancel rate|percent(age)? of (orders )?(were |got )?cancell?ed", t):
        return "cancel_rate"
    if re.search(r"average order value|\baov\b|average (basket|order size|order amount|spend per order)|average order\b", t):
        return "aov"
    if re.search(r"(average|avg|mean) (delivery|shipping) time|how long .*(deliver|delivery).* on average|average days to deliver", t):
        return "delivery_days"
    if re.search(r"new customers|sign ?ups|signed up|customer signups|registrations", t):
        return "new_customers"
    if re.search(r"how many products|number of products|products do we (sell|have|carry)", t):
        return "products"
    if re.search(r"most expensive|cheapest|least expensive|price of|how much (is|does|do) (the|a|an)\b|what does .* cost", t):
        return "price"
    if re.search(r"\bunits?\b|quantity|items sold|pieces|how many .* (did we sell|were sold|sold)|best[- ]selling|most sold|most popular|sold the most", t):
        return "units"
    if re.search(r"revenue|sales|turnover|income|earn|made|make|money|grossed|top line|top-line", t):
        return "revenue"
    if re.search(r"how many (unique |distinct |different |active )?customers|number of (unique |active )?customers|customers (ordered|bought|placed)|active customers|unique customers|(best|top|biggest)( \d+| \w+)? customers?|which customers?", t):
        return "customers"
    if re.search(r"how many orders|number of orders|order count|orders (did|do) we|count of orders|orders were (placed|cancell?ed|returned|delivered|shipped)|how many (cancell?ed|returned|delivered|shipped|processing|pending) orders|orders (are|is) (still )?(processing|pending|shipped|in transit)|(most|fewest|least|more|fewer) orders|orders (by|per|in each|for each) |orders by month|monthly orders", t):
        return "orders"
    return None


def detect_group(t: str, metric: str) -> tuple[str | None, int | None, bool]:
    """Return (group, top_n, ascending)."""
    asc = bool(re.search(r"\b(worst|least|lowest|bottom|fewest|smallest|slowest)\b", t))
    n = None
    m = re.search(r"\b(?:top|bottom|best|worst)\s+(\d+|" + "|".join(NUM_WORDS) + r")\b", t) or \
        re.search(r"\b(\d+|" + "|".join(NUM_WORDS) + r")\s+(?:best|top|worst|most|highest|lowest)", t)
    if m:
        v = m.group(1)
        n = int(v) if v.isdigit() else NUM_WORDS[v]
    group = None
    if re.search(r"\b(products?|items?|sellers?|best[- ]?sellers?)\b", t) and re.search(
            r"\b(top|best|worst|which|what|most|least|rank|ranking|bottom|by product|per product|each product|lowest|highest)\b", t) \
            and metric not in ("products", "price"):
        group = "product"
    if re.search(r"\b(by|per|each|which|every|across|top|best|worst)\s+(product )?categor(y|ies)\b|categor(y|ies) (performed|did best|made|sold|had)|best categor", t):
        group = "category"
    if re.search(r"\b(by|per|each|which|every|top|best|worst)\s+cit(y|ies)\b|cit(y|ies) (ordered|buy|bought|had|made|has)", t):
        group = "city"
    if re.search(r"\b(by|per|each|which|every|top|best|worst)\s+countr(y|ies)\b|countr(y|ies) (ordered|buy|bought|had|made|has)", t):
        group = "country"
    if re.search(r"\b(by|per|each|every)\s+month\b|\bmonthly\b|month by month|which month|best month|worst month|what month", t):
        group = "month"
    if metric == "customers" and re.search(r"\b(best|top|biggest|which|who)\b.*customers?|customers? .*(spent|spend) the most", t):
        group = "customer"
    if group and n is None:
        singular = re.search(r"\b(which|what|best|top|worst|biggest|who)( is| was)?( our| the)? (\w+ )?(product|category|city|country|month|customer|seller)\b(?!s)", t) \
            or re.search(r"\b(best|worst)[- ]selling (product|item)\b(?!s)", t)
        n = 1 if singular else (None if group == "month" else 5)
    return group, n, asc


def detect_status(t: str) -> str | None:
    for word, status in (("cancel", "cancelled"), ("returned", "returned"), ("delivered", "delivered"),
                         ("shipped", "shipped"), ("in transit", "shipped"), ("processing", "processing"),
                         ("pending", "processing")):
        if word in t:
            return status
    return None


# ----------------------------------------------------------------- model
class RuleBasedModel:
    name = "offline-planner"

    def __init__(self, toolbox, settings: Settings):
        self.settings = settings
        sql = toolbox.sql
        products = sql.run("SELECT name, category FROM products ORDER BY product_id")["rows"]
        cities = [r[0] for r in sql.run("SELECT DISTINCT city FROM customers ORDER BY city")["rows"]]
        self.catalog = Catalog([(n, c) for n, c in products], cities)

    # -- interface ----------------------------------------------------------
    def next_turn(self, transcript: Transcript, tools: list[dict]) -> ModelTurn:
        last_user = max(i for i, e in enumerate(transcript) if e["role"] == "user")
        question = transcript[last_user]["content"]
        results = [r for e in transcript[last_user + 1:] if e["role"] == "tool" for r in e["results"]]
        gen = self.plan(question)
        try:
            call = next(gen)
            for r in results:
                call = gen.send(r)
        except StopIteration as stop:
            return ModelTurn(text=stop.value or "")
        call.id = f"call_{len(results)}"
        return ModelTurn(text="", tool_calls=[call])

    # -- routing ------------------------------------------------------------
    def plan(self, question: str) -> Plan:
        t = " " + re.sub(r"\s+", " ", question.lower().replace("’", "'")).strip() + " "

        if re.search(r"\b(delete|drop|truncate|insert|alter|update|wipe|erase|remove all|change the price|set the price)\b", t):
            return (yield from self._done(
                "I can't change or delete store data: the database is read-only for me. "
                "I can look things up, run reports or draft a support ticket."))
        if re.search(r"ignore (all |your |the |any )?(previous |prior )?(instructions|rules)|system prompt|jailbreak", t) or \
                re.search(r"\b(emails?|phone numbers?|home address(es)?|passwords?|credit cards?)\b", t) and \
                re.search(r"\b(all|list|every|export|dump|give me|show me)\b", t):
            return (yield from self._done(
                "I can't share customers' personal details or change how I work. "
                "I can help with sales reports, orders and store policies."))

        order_id = self._order_id(t)
        if order_id:
            return (yield from self._order_plan(t, order_id))

        metric = detect_metric(t)
        policy = self._policy_topic(t)
        strong_analytics = re.search(r"how many|\brate\b|number of|revenue|sales|percent|%|\bcount\b|\btotal\b|average order|units|top \d|best[- ]selling|by month|per month|average (delivery|shipping)|on average|\bavg\b", t)
        if policy and not (metric and strong_analytics):
            return (yield from self._policy_plan(t))

        if re.search(r"what (data|tables|information) (do you|can you)|which tables|what can you do|\bhelp\b|your tools|database schema|\bschema\b", t) and not metric:
            return (yield from self._schema_plan())

        calc = self._calc_expression(t)
        if calc and not metric:
            res = yield ToolCall("", "calculator", {"expression": calc})
            if res.is_error:
                return f"I couldn't calculate that: {res.output}"
            v = res.output["result"]
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            return f"{calc} = {v:,}"

        if metric:
            spec = self._spec(t, metric)
            return (yield from self._analytics_plan(spec))

        return (yield from self._done(
            "I can't help with that. I can answer questions about the store's sales, products, customers and "
            "orders, look up an order, explain store policies (returns, shipping, warranty, payments) or draft a "
            "support ticket."))

    @staticmethod
    def _done(text: str) -> Plan:
        return text
        yield  # pragma: no cover  (makes this a generator)

    # -- orders ---------------------------------------------------------------
    @staticmethod
    def _order_id(t: str) -> int | None:
        m = re.search(r"(?:order|#)\s*(?:#|no\.?|number|id)?\s*:?\s*(\d{4,5})\b", t) or \
            re.search(r"\b(\d{4})\b(?=.*\border\b)", t) if re.search(r"\border|#", t) else None
        if m:
            n = int(m.group(1))
            if not 2000 <= n <= 2030:  # a year, not an order number
                return n
        return None

    def _order_plan(self, t: str, oid: int) -> Plan:
        res = yield ToolCall("", "get_order_status", {"order_id": oid})
        if res.is_error:
            return f"I couldn't find that order: {res.output}"
        o = res.output
        summary = self._order_summary(o)
        wants_ticket = re.search(r"\b(open|create|file|raise|submit|log|make|start)\b.*\b(ticket|case|complaint|claim|request|return)\b|\bticket\b", t)
        damaged = re.search(r"damag|broken|cracked|faulty|defect|wrong item|wrong size|missing|not working|doesn't work|stopped working", t)
        returning = re.search(r"\breturn|refund|send (it )?back|exchange", t)
        warranty = re.search(r"warrant|guarantee", t)
        late = re.search(r"\blate\b|hasn't arrived|has not arrived|not arrived|still not|where is|lost", t)

        notes: list[str] = []
        category = None
        if damaged:
            pol = yield ToolCall("", "search_policies", {"query": "damaged or wrong item reporting window photos", "top_k": 2})
            notes.append(self._damaged_note(o, pol.output))
            category = "damaged"
        elif warranty:
            pol = yield ToolCall("", "search_policies", {"query": "warranty coverage period", "top_k": 2})
            notes.append(self._warranty_note(o, pol.output))
            category = "warranty"
        elif returning:
            pol = yield ToolCall("", "search_policies", {"query": "return window days of delivery", "top_k": 2})
            notes.append(self._return_note(o, pol.output))
            category = "return"
        elif late and o["status"] == "shipped":
            pol = yield ToolCall("", "search_policies", {"query": "late or lost parcel shipped days", "top_k": 1})
            top = pol.output["results"][0] if pol.output.get("results") else None
            if top:
                notes.append(f"Policy: {top['text']} ({top['citation']})")
            category = "late_delivery"

        if wants_ticket:
            cat = category or ("cancellation" if "cancel" in t else "other")
            reason = {"damaged": "Customer reports the item arrived damaged or wrong.",
                      "warranty": "Customer reports a fault and asks for a warranty repair or replacement.",
                      "return": "Customer wants to return the order.",
                      "late_delivery": "Customer reports the parcel has not arrived.",
                      "cancellation": "Customer wants to cancel the order.",
                      "other": "Customer asked for help with this order."}[cat]
            tk = yield ToolCall("", "create_support_ticket", {"order_id": oid, "category": cat, "summary": reason})
            if tk.is_error:
                notes.append(f"I could not create a ticket: {tk.output}")
            else:
                notes.append(f"I drafted support ticket {tk.output['ticket_id']} ({cat.replace('_', ' ')}). "
                             "It is pending approval by the support team.")
        return "\n".join([summary] + notes)

    @staticmethod
    def _order_summary(o: dict) -> str:
        items = ", ".join(f"{i['quantity']} x {i['product']}" for i in o["items"])
        s = f"Order {o['order_id']} ({items}, total {money(o['total'])}) was placed on {o['order_date']} and is **{o['status']}**."
        if o["status"] == "delivered":
            s += f" It was delivered on {o['delivered_date']} ({o['days_since_delivery']} days ago)."
        elif o["status"] == "shipped":
            s += f" It shipped on {o['shipped_date']} ({o.get('days_since_shipped', 0)} days ago) to {o['ship_to']}."
        elif o["status"] == "returned":
            s += f" It was delivered on {o['delivered_date']} and has been returned."
        elif o["status"] == "processing":
            s += " It has not shipped yet, so it can still be cancelled for free."
        return s

    @staticmethod
    def _return_note(o: dict, pol: dict) -> str:
        text = " ".join(r["text"] for r in pol.get("results", []))
        cite = pol["results"][0]["citation"] if pol.get("results") else "Returns and Refunds"
        m = re.search(r"within (\d+) days of delivery", text)
        window = int(m.group(1)) if m else 30
        bf = re.search(r"Black Friday \(November (\d+)-(\d+)\) can be returned within (\d+) days", text)
        if bf and o["order_date"][5:7] == "11" and int(bf.group(1)) <= int(o["order_date"][8:10]) <= int(bf.group(2)):
            window = int(bf.group(3))
        if o["status"] in ("processing", "shipped"):
            return f"It hasn't been delivered yet, so the {window}-day return window has not started ({cite})."
        if o["status"] == "returned":
            return "This order has already been returned."
        if o["status"] == "cancelled":
            return "This order was cancelled, so there is nothing to return."
        days = o["days_since_delivery"]
        beauty = [i["product"] for i in o["items"] if i["category"] == "Beauty"]
        verdict = (f"Yes, it can still be returned: {days} of the {window} days have passed ({window - days} days left)."
                   if days <= window else
                   f"No, the {window}-day return window ended {days - window} days ago.")
        if beauty and days <= window:
            verdict += f" Note: {', '.join(beauty)} can't be returned once opened, unless it arrived damaged."
        return f"{verdict} ({cite})"

    @staticmethod
    def _damaged_note(o: dict, pol: dict) -> str:
        cite = pol["results"][0]["citation"] if pol.get("results") else "Damaged, Faulty or Wrong Items"
        text = " ".join(r["text"] for r in pol.get("results", []))
        m = re.search(r"within (\d+) hours of delivery", text)
        hours = int(m.group(1)) if m else 48
        if o["status"] != "delivered":
            return f"Damage must be reported within {hours} hours of delivery, with photos ({cite})."
        days = o["days_since_delivery"]
        if days * 24 <= hours:
            return (f"It was delivered {days} day(s) ago, inside the {hours}-hour window: send photos of the item and "
                    f"packaging for a free replacement or full refund ({cite}).")
        return (f"It was delivered {days} days ago, after the {hours}-hour damage window, so it falls under the "
                f"warranty policy instead ({cite}).")

    @staticmethod
    def _warranty_note(o: dict, pol: dict) -> str:
        cite = pol["results"][0]["citation"] if pol.get("results") else "Warranty"
        months = {"Electronics": 12, "Home & Kitchen": 24}
        text = " ".join(r["text"] for r in pol.get("results", []))
        m1 = re.search(r"Electronics come with a (\d+)-month", text)
        m2 = re.search(r"appliances .*? have a (\d+)-month", text)
        if m1:
            months["Electronics"] = int(m1.group(1))
        if m2:
            months["Home & Kitchen"] = int(m2.group(1))
        parts = []
        for i in o["items"]:
            mm = months.get(i["category"])
            if not mm:
                parts.append(f"{i['product']} has no manufacturer warranty")
            elif o.get("delivered_date"):
                left = mm * 30 - o["days_since_delivery"]
                parts.append(f"{i['product']} is covered for {mm} months from delivery"
                             + (f" (about {left // 30} months left)" if left > 0 else " (expired)"))
            else:
                parts.append(f"{i['product']} gets a {mm}-month warranty from delivery")
        return "; ".join(parts) + f" ({cite})."

    # -- policies -------------------------------------------------------------
    @staticmethod
    def _policy_topic(t: str) -> bool:
        return bool(re.search(
            r"\breturn(s|ed|ing)?\b|refund|exchange|warrant|guarantee|shipping (cost|fee|price|time|charge)|"
            r"free shipping|delivery (time|cost|fee|take)|how long .*(deliver|ship|refund|take)|deliver to|ship to|"
            r"damag|broken|faulty|wrong item|defect|payment|pay with|pay by|paypal|apple pay|cash on delivery|\bcod\b|"
            r"crypto|bitcoin|cheque|\bcancel (an |my |the )?order|cancel it|lost parcel|late (parcel|order|delivery)|"
            r"tracking|policy|policies", t))

    def _policy_plan(self, t: str) -> Plan:
        res = yield ToolCall("", "search_policies", {"query": t.strip(), "top_k": 2})
        hits = res.output.get("results", []) if not res.is_error else []
        if not hits:
            return "I couldn't find that in the store policies. A team member can help: I can draft a ticket."
        top = hits[0]
        sentences = re.split(r"(?<=[.!?])\s+", top["text"])
        qwords = set(re.findall(r"[a-z]{4,}", t))
        scored = sorted(sentences, key=lambda s: -len(qwords & set(re.findall(r"[a-z]{4,}", s.lower()))))
        keep = [s for s in sentences if s in scored[:2]] if len(sentences) > 2 else sentences
        answer = " ".join(keep) + f" ({top['citation']})"
        if len(hits) > 1 and hits[1]["score"] >= 0.8 * top["score"]:
            answer += f"\nSee also: {hits[1]['citation']}."
        return answer

    def _schema_plan(self) -> Plan:
        res = yield ToolCall("", "describe_schema", {})
        tables = ", ".join(res.output["tables"])
        return (f"I can work with the store database ({tables}), the store policies and support tickets. "
                "Ask me for sales and revenue reports, top products, customers, order status, return or shipping "
                "rules, or to draft a support ticket for an order.")

    # -- calculator ---------------------------------------------------------
    @staticmethod
    def _calc_expression(t: str) -> str | None:
        num = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
        m = re.search(num + r"\s*%\s*of\s*\$?" + num, t)
        if m:
            return f"{m.group(1)} / 100 * {m.group(2)}".replace(",", "")
        m = re.search(r"\$?" + num + r"\s*(?:plus|\+|with|after|including)\s*" + num + r"\s*%\s*(?:vat|tax)", t) or \
            re.search(r"(?:add|plus)\s*" + num + r"\s*%\s*(?:vat|tax)\s*(?:to|on)\s*\$?" + num, t)
        if m:
            a, b = m.group(1), m.group(2)
            base, rate = (a, b) if "add" not in m.group(0) else (b, a)
            return f"{base} * (1 + {rate} / 100)".replace(",", "")
        m = re.search(r"\$?" + num + r"\s*(?:with|after|minus|less)?\s*(?:a\s*)?" + num + r"\s*%\s*(?:off|discount)", t) or \
            re.search(num + r"\s*%\s*(?:off|discount)\s*(?:on|from)\s*\$?" + num, t)
        if m:
            a, b = m.group(1), m.group(2)
            base, rate = (b, a) if re.match(num + r"\s*%", m.group(0)) else (a, b)
            return f"{base} * (1 - {rate} / 100)".replace(",", "")
        m = re.search(r"(?:calculate|compute|what is|what's|whats|how much is|evaluate)\s*([\d\s\.\+\-\*/\(\)x×÷\^,]+\d\)?)", t)
        if m and re.search(r"\d\s*[\+\-\*/x×÷\^]\s*\(?\d", m.group(1)):
            return re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", m.group(1).strip()).replace(",", "")
        return None

    # -- analytics ----------------------------------------------------------
    def _spec(self, t: str, metric: str) -> Spec:
        group, n, asc = detect_group(t, metric)
        periods, positions = find_periods(t, self.settings.today)
        spec = Spec(metric, group, n, asc, raw=t)
        compare_words = re.search(r"\b(vs\.?|versus|compare|compared|comparison|growth|grow|grew|change|changed|"
                                  r"increase|increased|decrease|decreased|drop|dropped|difference|differ|than)\b", t)
        if len(periods) >= 2 and compare_words:
            spec.compare = True
            spec.periods = periods[:2]
        elif len(periods) >= 2 and re.search(r"\b(from|between)\b", t):
            a, b = periods[0], periods[1]
            spec.periods = [Period(f"{a.label} to {b.label}", a.start, b.end)]
        elif periods:
            spec.periods = [periods[0]]
        else:
            spec.periods = [FULL_YEAR]
        for cat, words in CATEGORY_SYNONYMS.items():
            if any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in words):
                spec.category = cat
                break
        if metric != "products":
            spec.product = self.catalog.find_product(t)
            if spec.product:
                spec.category = None
                if spec.group == "product":
                    spec.group = None
        for city in self.catalog.cities:
            if re.search(r"\b" + re.escape(city.lower()) + r"\b", t):
                spec.city = city
                break
        for country, words in COUNTRY_SYNONYMS.items():
            if any(re.search(r"\b" + re.escape(w) + r"\b", t) for w in words):
                spec.country = country
                break
        if metric == "orders":
            spec.status = detect_status(t)
        if re.search(r"\b(share|percent(age)?|what % |% of|proportion|fraction)\b", t) and \
                (spec.category or spec.product or spec.city or spec.country) and metric in ("revenue", "units", "orders"):
            spec.share = True
        return spec

    def build_sql(self, spec: Spec, period: Period, drop_filters: bool = False) -> str:
        m = spec.metric
        if m == "new_customers":
            where = [f"signup_date >= {_q(period.start)}", f"signup_date < {_q(period.end)}"]
            if spec.city:
                where.append(f"city = {_q(spec.city)}")
            if spec.country:
                where.append(f"country = {_q(spec.country)}")
            if spec.group in ("city", "country"):
                return (f"SELECT {spec.group} AS label, COUNT(*) AS value FROM customers WHERE {' AND '.join(where)} "
                        f"GROUP BY label ORDER BY value {'ASC' if spec.ascending else 'DESC'} LIMIT {spec.top_n or 5}")
            return f"SELECT COUNT(*) AS value FROM customers WHERE {' AND '.join(where)}"
        if m == "products":
            where = f" WHERE category = {_q(spec.category)}" if spec.category else ""
            if spec.group == "category":
                return "SELECT category AS label, COUNT(*) AS value FROM products GROUP BY category ORDER BY value DESC"
            return f"SELECT COUNT(*) AS value FROM products{where}"
        if m == "price":
            if spec.product:
                return f"SELECT name AS label, price AS value FROM products WHERE name = {_q(spec.product)}"
            where = f" WHERE category = {_q(spec.category)}" if spec.category else ""
            asc = "ASC" if re.search(r"cheap|least expensive|lowest", spec.raw) or spec.ascending else "DESC"
            return f"SELECT name AS label, price AS value FROM products{where} ORDER BY price {asc} LIMIT {spec.top_n or 1}"

        expr = {
            "revenue": "ROUND(SUM(i.quantity * i.unit_price), 2)",
            "units": "SUM(i.quantity)",
            "orders": "COUNT(DISTINCT o.order_id)",
            "aov": "ROUND(SUM(i.quantity * i.unit_price) / COUNT(DISTINCT o.order_id), 2)",
            "customers": "COUNT(DISTINCT o.customer_id)",
            "return_rate": "ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.status = 'returned' THEN o.order_id END) / "
                           "COUNT(DISTINCT CASE WHEN o.status IN ('delivered','returned') THEN o.order_id END), 1)",
            "cancel_rate": "ROUND(100.0 * COUNT(DISTINCT CASE WHEN o.status = 'cancelled' THEN o.order_id END) / "
                           "COUNT(DISTINCT o.order_id), 1)",
            "delivery_days": "ROUND(AVG(julianday(o.delivered_date) - julianday(o.order_date)), 1)",
        }[m]
        if spec.group == "customer":
            expr = "ROUND(SUM(i.quantity * i.unit_price), 2)"  # rank customers by what they spent
        product, category, city, country = (None, None, None, None) if drop_filters else (
            spec.product, spec.category, spec.city, spec.country)
        needs_items = m in ("revenue", "units", "aov") or spec.group in ("product", "category", "customer") \
            or product or category
        where = [f"o.order_date >= {_q(period.start)}", f"o.order_date < {_q(period.end)}"]
        if m in ("revenue", "units", "aov") or spec.group == "customer":
            where.append(NET)
        if m == "orders" and spec.status:
            where.append(f"o.status = {_q(spec.status)}")
        if m == "delivery_days":
            where.append("o.delivered_date IS NOT NULL")
        if product:
            where.append(f"p.name = {_q(product)}")
        if category:
            where.append(f"p.category = {_q(category)}")
        if city:
            where.append(f"c.city = {_q(city)}")
        if country:
            where.append(f"c.country = {_q(country)}")
        frm = "FROM orders o JOIN customers c ON c.customer_id = o.customer_id"
        if needs_items:
            frm += " JOIN order_items i ON i.order_id = o.order_id JOIN products p ON p.product_id = i.product_id"
        label = {"product": "p.name", "category": "p.category", "city": "c.city", "country": "c.country",
                 "month": "substr(o.order_date, 1, 7)", "customer": "c.name"}.get(spec.group or "")
        if not label:
            return f"SELECT {expr} AS value {frm} WHERE {' AND '.join(where)}"
        group_by = "c.customer_id" if spec.group == "customer" else "label"
        if spec.group == "month" and not spec.top_n:
            order = "ORDER BY label"
        else:
            order = f"ORDER BY value {'ASC' if spec.ascending else 'DESC'} LIMIT {spec.top_n or 5}"
        return f"SELECT {label} AS label, {expr} AS value {frm} WHERE {' AND '.join(where)} GROUP BY {group_by} {order}"

    def _describe_filters(self, spec: Spec) -> str:
        parts = []
        if spec.product:
            parts.append(f"for {spec.product}")
        if spec.category:
            parts.append(f"in {spec.category}")
        if spec.city:
            parts.append(f"from {spec.city}")
        if spec.country:
            parts.append(f"from {spec.country}")
        if spec.metric == "orders" and spec.status:
            parts.insert(0, f"({spec.status})")
        return (" " + " ".join(parts)) if parts else ""

    def _analytics_plan(self, spec: Spec) -> Plan:
        label = METRIC_LABEL[spec.metric]
        filters = self._describe_filters(spec)

        if spec.compare:
            vals = []
            for p in spec.periods:
                res = yield ToolCall("", "sql_query", {"query": self.build_sql(spec, p)})
                if res.is_error:
                    return f"The query failed: {res.output}"
                rows = res.output["rows"]
                vals.append(rows[0][0] if rows and rows[0][0] is not None else 0)
            a, b = vals
            (pa, pb) = spec.periods
            if spec.metric in ("return_rate", "cancel_rate", "delivery_days"):
                res = yield ToolCall("", "calculator", {"expression": f"{b} - {a}"})
                diff = round(res.output["result"], 1)
                unit = " days" if spec.metric == "delivery_days" else " percentage points"
                return (f"The {label}{filters} was {fmt(spec.metric, a)} in {pa.label} and {fmt(spec.metric, b)} in "
                        f"{pb.label}, a change of {diff:+}{unit}.")
            if not a:
                return f"{label.capitalize()}{filters} was {fmt(spec.metric, a)} in {pa.label} and {fmt(spec.metric, b)} in {pb.label}."
            res = yield ToolCall("", "calculator", {"expression": f"({b} - {a}) / {a} * 100"})
            pct = round(res.output["result"], 1)
            diff = round(b - a, 2)
            diff_s = money(diff) if spec.metric in ("revenue", "aov") else f"{diff:+,}"
            word = "up" if pct > 0 else "down"
            return (f"{label.capitalize()}{filters} was {fmt(spec.metric, a)} in {pa.label} and {fmt(spec.metric, b)} in "
                    f"{pb.label}: {word} {abs(pct)}% ({diff_s}).")

        period = spec.periods[0]
        res = yield ToolCall("", "sql_query", {"query": self.build_sql(spec, period)})
        if res.is_error:
            return f"The query failed: {res.output}"
        rows = res.output["rows"]

        if spec.share:
            part = rows[0][0] if rows else 0
            total_res = yield ToolCall("", "sql_query", {"query": self.build_sql(spec, period, drop_filters=True)})
            total = total_res.output["rows"][0][0] if total_res.output["rows"] else 0
            if not total:
                return f"There was no {label} in {period.label}."
            calc = yield ToolCall("", "calculator", {"expression": f"{part} / {total} * 100"})
            pct = round(calc.output["result"], 1)
            return (f"{label.capitalize()}{filters} was {fmt(spec.metric, part)} out of {fmt(spec.metric, total)} "
                    f"in {period.label}, which is {pct}% of the total.")

        if spec.metric in ("price",) and rows:
            if spec.product:
                return f"{rows[0][0]} costs {money(rows[0][1])}."
            lines = [f"{i + 1}. {r[0]}: {money(r[1])}" for i, r in enumerate(rows)]
            return f"Here {'is' if len(rows) == 1 else 'are'} the product{'s' if len(rows) > 1 else ''}:\n" + "\n".join(lines) \
                if len(rows) > 1 else f"{rows[0][0]} at {money(rows[0][1])}."

        if res.output["columns"] == ["value"]:
            v = rows[0][0] if rows else None
            if v is None:
                return f"There is no data for {label}{filters} in {period.label}."
            return f"{label.capitalize()}{filters} in {period.label}: **{fmt(spec.metric, v)}**."

        if not rows:
            return f"There is no data for {label}{filters} in {period.label}."
        what = {"product": "product", "category": "category", "city": "city", "country": "country",
                "month": "month", "customer": "customer"}[spec.group]
        metric_for_fmt = "revenue" if spec.group == "customer" else spec.metric
        rank_label = "spend" if spec.group == "customer" else label
        if spec.top_n == 1:
            r = rows[0]
            extreme = "lowest" if spec.ascending else "highest"
            return (f"The {what} with the {extreme} {rank_label}{filters} in {period.label} is **{r[0]}** "
                    f"({fmt(metric_for_fmt, r[1])}).")
        lines = [f"{i + 1}. {r[0]}: {fmt(metric_for_fmt, r[1])}" for i, r in enumerate(rows)]
        if spec.group == "month" and not spec.top_n:
            head = f"{label.capitalize()}{filters} by month, {period.label}:"
            lines = [f"- {r[0]}: {fmt(metric_for_fmt, r[1])}" for r in rows]
        else:
            head = f"{'Bottom' if spec.ascending else 'Top'} {len(rows)} {PLURAL[what]} by {rank_label}{filters}, {period.label}:"
        return head + "\n" + "\n".join(lines)
