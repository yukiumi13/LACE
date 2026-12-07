from __future__ import annotations

from typing import Dict, List, Optional

from lace.eval.webshop.reward import purchase_score
from lace.eval.webshop.store import WebShopStore

PRODUCT_WINDOW = 10
BACK_TO_SEARCH, NEXT_PAGE, PREV_PAGE, BUY_NOW = "Back to Search", "Next >", "< Prev", "Buy Now"
SUB_PAGES = ("Description", "Features", "Reviews")
MAX_SUB_PAGE_CHARS = 2000


class ShopSession:
    def __init__(self, shop: WebShopStore, goal: dict):
        self.shop = shop
        self.goal = goal
        self.page = "search"
        self.keywords: Optional[str] = None
        self.results: List[str] = []
        self.page_no = 0
        self.asin: Optional[str] = None
        self.options: Dict[str, str] = {}
        self.sub: Optional[str] = None
        self.purchase: Optional[dict] = None

    @property
    def done(self) -> bool:
        return self.page == "done"


    def search(self, query: str, results: Optional[List[str]] = None) -> str:
        if self.page != "search":
            return self._invalid("search is only available on the search page "
                                 f"(click [{BACK_TO_SEARCH}] first)")
        keywords = " ".join(str(query).lower().split(" ")).strip()
        if not keywords:
            return self._invalid("empty search query")
        self.keywords = keywords
        self.results = self.shop.search([keywords])[0] if results is None else results
        self._to_results(1)
        return self.render()

    def click(self, target: str) -> str:
        target = str(target).strip()
        if len(target) >= 2 and target[0] == "[" and target[-1] == "]":
            target = target[1:-1].strip()
        name = target.lower()
        clickables = self.clickables()
        if name not in clickables:
            return self._invalid(f"[{target}] is not clickable on this page")
        kind, value = clickables[name]
        if kind == "back":
            self.page, self.keywords, self.results, self.page_no = "search", None, [], 0
            self.asin, self.options, self.sub = None, {}, None
        elif kind == "next":
            self._to_results(self.page_no + 1)
        elif kind == "prev":
            if self.page == "results":
                self._to_results(self.page_no - 1)
            elif self.page == "item":
                self._to_results(self.page_no)
            else:
                self.page, self.sub = "item", None
        elif kind == "product":
            self.page, self.asin = "item", value
        elif kind == "option":
            self.options[value] = name
        elif kind == "sub":
            self.page, self.sub = "sub", value
        elif kind == "buy":
            product = self.shop.product(self.asin)
            score, info = purchase_score(product, self.goal, product["price"], self.options)
            self.page = "done"
            self.purchase = {"asin": self.asin, "options": dict(self.options), "price": product["price"],
                             "score": score, "info": info}
        return self.render()

    def _to_results(self, page_no: int) -> None:
        self.page, self.page_no, self.asin, self.options, self.sub = "results", page_no, None, {}, None

    def clickables(self) -> Dict[str, tuple]:
        c: Dict[str, tuple] = {}
        if self.page in ("results", "item", "sub"):
            c[BACK_TO_SEARCH.lower()] = ("back", None)
        if self.page == "results":
            if self.page_no > 1:
                c[PREV_PAGE.lower()] = ("prev", None)
            c[NEXT_PAGE.lower()] = ("next", None)
            for asin in self._page_asins():
                c[asin.lower()] = ("product", asin)
        elif self.page == "item":
            c[PREV_PAGE.lower()] = ("prev", None)
            for s in SUB_PAGES:
                c[s.lower()] = ("sub", s)
            c[BUY_NOW.lower()] = ("buy", None)
            for opt_name, values in self.shop.product(self.asin)["options"].items():
                for v in values:
                    c[v] = ("option", opt_name)
        elif self.page == "sub":
            c[PREV_PAGE.lower()] = ("prev", None)
        return c

    def _page_asins(self) -> List[str]:
        return self.results[(self.page_no - 1) * PRODUCT_WINDOW: self.page_no * PRODUCT_WINDOW]


    def _invalid(self, why: str) -> str:
        return f"Invalid action: {why}. Nothing changed.\n\n{self.render()}"

    def render(self) -> str:
        if self.page == "search":
            return "[Search page] Use the search tool to search for products."
        if self.page == "done":
            p = self.purchase
            opts = ", ".join(f"{k}: {v}" for k, v in p["options"].items()) or "none"
            return (f"Order placed: [{p['asin']}] (options: {opts}). "
                    "The shopping session is over; no further actions are possible.")
        lines = [f"[{BACK_TO_SEARCH}]"]
        if self.page == "results":
            lines.append(f"Page {self.page_no} (Total results: {len(self.results)})")
            if self.page_no > 1:
                lines.append(f"[{PREV_PAGE}]")
            lines.append(f"[{NEXT_PAGE}]")
            for asin in self._page_asins():
                p = self.shop.product(asin)
                lines += [f"[{asin}]", p["Title"], p["Price"]]
            return "\n".join(lines)
        p = self.shop.product(self.asin)
        lines.append(f"[{PREV_PAGE}]")
        if self.page == "sub":
            if self.sub == "Description":
                body = p["Description"]
            elif self.sub == "Features":
                body = "\n".join(b for b in p["BulletPoints"] if b)
            else:
                body = ""
            body = body.strip() or f"(no {self.sub.lower()})"
            if len(body) > MAX_SUB_PAGE_CHARS:
                body = body[:MAX_SUB_PAGE_CHARS] + " ...(truncated)"
            return "\n".join(lines + [body])
        for opt_name, values in p["options"].items():
            lines.append(f"{opt_name}: " + " ".join(f"[{v}]" for v in values))
        if self.options:
            lines.append("Selected: " + ", ".join(f"{k}: {v}" for k, v in self.options.items()))
        lines += [p["Title"], f"Price: {p['Price']}", "Rating: N.A."]
        lines += [f"[{s}]" for s in SUB_PAGES] + [f"[{BUY_NOW}]"]
        return "\n".join(lines)
