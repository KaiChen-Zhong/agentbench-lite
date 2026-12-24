"""Web Browser Scenario Environment supporting both Instant DOM Sim and Real Playwright Chromium."""

from __future__ import annotations

import json
import os
from typing import Any

from bs4 import BeautifulSoup, Tag

from agentbench.environments.base import BaseTaskEnvironment, ToolDefinition
from agentbench.sandbox.base import BaseSandbox
from agentbench.schemas.task import TaskSpec


class WebBrowserEnvironment(BaseTaskEnvironment):
    """
    Deterministic multi-page DOM interaction engine (`web_engine="dom_sim"`).

    Maintains live BeautifulSoup DOM trees per virtual URL, tracks navigation history,
    mutates input/select/checkbox attributes and result banners on click/submit,
    and persists terminal DOM state into sandbox workspace for StateGrader verification.
    """

    def __init__(self, task: TaskSpec, sandbox: BaseSandbox) -> None:
        self.pages: dict[str, BeautifulSoup] = {}
        for url, html in task.environment.web_pages.items():
            self.pages[url] = BeautifulSoup(html, "html.parser")
        self.current_url: str = task.environment.initial_url
        if self.current_url not in self.pages and self.pages:
            self.current_url = next(iter(self.pages.keys()))
        self.navigation_history: list[str] = [self.current_url]
        self.submitted_forms: list[dict[str, Any]] = []
        super().__init__(task, sandbox)
        self._flush_state()

    def _flush_state(self) -> None:
        state_file = self.sandbox.root_dir / ".sandbox_dom_terminal.json"
        serialized = {
            "engine": "dom_sim",
            "current_url": self.current_url,
            "navigation_history": self.navigation_history,
            "submitted_forms": self.submitted_forms,
            "pages": {url: str(soup) for url, soup in self.pages.items()},
        }
        state_file.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")

    def _current_soup(self) -> BeautifulSoup:
        if self.current_url not in self.pages:
            raise ValueError(f"404 Page Not Found: {self.current_url}")
        return self.pages[self.current_url]

    def _register_tools(self) -> None:
        self._all_tools = {
            "navigate": ToolDefinition(
                name="navigate",
                description="Navigate browser tab to a target URL.",
                parameters_schema={
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                    "required": ["url"],
                    "additionalProperties": False,
                },
                handler=self._navigate,
            ),
            "get_page_snapshot": ToolDefinition(
                name="get_page_snapshot",
                description="Return current URL, page title, interactive controls, and visible text.",
                parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
                handler=self._get_page_snapshot,
            ),
            "query_selector": ToolDefinition(
                name="query_selector",
                description="Query elements matching a CSS selector on the current page.",
                parameters_schema={
                    "type": "object",
                    "properties": {"selector": {"type": "string"}},
                    "required": ["selector"],
                    "additionalProperties": False,
                },
                handler=self._query_selector,
            ),
            "fill_input": ToolDefinition(
                name="fill_input",
                description="Fill text value into an <input> or <textarea> matched by CSS selector.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "selector": {"type": "string"},
                        "value": {"type": "string"},
                    },
                    "required": ["selector", "value"],
                    "additionalProperties": False,
                },
                handler=self._fill_input,
            ),
            "select_option": ToolDefinition(
                name="select_option",
                description="Select an <option> value inside a <select> dropdown matched by CSS selector.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "selector": {"type": "string"},
                        "value": {"type": "string"},
                    },
                    "required": ["selector", "value"],
                    "additionalProperties": False,
                },
                handler=self._select_option,
            ),
            "click_element": ToolDefinition(
                name="click_element",
                description="Click a button, link, or interactive DOM element matched by CSS selector.",
                parameters_schema={
                    "type": "object",
                    "properties": {"selector": {"type": "string"}},
                    "required": ["selector"],
                    "additionalProperties": False,
                },
                handler=self._click_element,
            ),
            "wait_for_selector": ToolDefinition(
                name="wait_for_selector",
                description="Wait until a CSS selector becomes visible in the DOM (SPA async rendering).",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "selector": {"type": "string"},
                        "timeout_ms": {"type": "integer", "default": 3000},
                    },
                    "required": ["selector"],
                    "additionalProperties": False,
                },
                handler=self._wait_for_selector,
            ),
        }

    async def _navigate(self, args: dict[str, Any]) -> dict[str, Any]:
        url = args["url"]
        if url not in self.pages:
            raise ValueError(f"URL '{url}' is unreachable or not in sandbox pages")
        self.current_url = url
        self.navigation_history.append(url)
        self._flush_state()
        soup = self._current_soup()
        title = soup.title.get_text(strip=True) if soup.title else ""
        return {"url": url, "title": title, "status": 200}

    async def _get_page_snapshot(self, _args: dict[str, Any]) -> dict[str, Any]:
        soup = self._current_soup()
        controls = []
        for el in soup.select("input, textarea, select, button, a[href]"):
            controls.append(
                {
                    "tag": el.name,
                    "id": el.get("id"),
                    "name": el.get("name"),
                    "type": el.get("type"),
                    "href": el.get("href"),
                    "value": el.get("value"),
                    "text": el.get_text(strip=True)[:80],
                }
            )
        return {
            "url": self.current_url,
            "title": soup.title.get_text(strip=True) if soup.title else "",
            "visible_text": " ".join(soup.stripped_strings)[:1500],
            "controls": controls,
        }

    async def _query_selector(self, args: dict[str, Any]) -> dict[str, Any]:
        soup = self._current_soup()
        elements = soup.select(args["selector"])
        results = []
        for el in elements[:20]:
            results.append(
                {
                    "tag": el.name,
                    "text": el.get_text(strip=True),
                    "attrs": dict(el.attrs),
                }
            )
        return {"count": len(elements), "elements": results}

    async def _wait_for_selector(self, args: dict[str, Any]) -> dict[str, Any]:
        soup = self._current_soup()
        el = soup.select_one(args["selector"])
        if el is None:
            raise TimeoutError(f"Selector '{args['selector']}' did not appear")
        return {"found": True, "selector": args["selector"], "text": el.get_text(strip=True)[:120]}

    async def _fill_input(self, args: dict[str, Any]) -> dict[str, Any]:
        soup = self._current_soup()
        el = soup.select_one(args["selector"])
        if el is None:
            raise ValueError(f"Input selector not found: {args['selector']}")
        if el.name == "textarea":
            el.string = args["value"]
        else:
            el["value"] = args["value"]
        self._flush_state()
        return {"status": "filled", "selector": args["selector"], "value": args["value"]}

    async def _select_option(self, args: dict[str, Any]) -> dict[str, Any]:
        soup = self._current_soup()
        sel = soup.select_one(args["selector"])
        if sel is None or sel.name != "select":
            raise ValueError(f"<select> not found for selector: {args['selector']}")
        matched = False
        for opt in sel.find_all("option"):
            if opt.get("value") == args["value"] or opt.get_text(strip=True) == args["value"]:
                opt["selected"] = "selected"
                matched = True
            elif "selected" in opt.attrs:
                del opt["selected"]
        if not matched:
            raise ValueError(f"Option '{args['value']}' not found in {args['selector']}")
        sel["data-selected"] = args["value"]
        self._flush_state()
        return {"status": "selected", "selector": args["selector"], "value": args["value"]}

    async def _click_element(self, args: dict[str, Any]) -> dict[str, Any]:
        soup = self._current_soup()
        el = soup.select_one(args["selector"])
        if el is None:
            raise ValueError(f"Clickable selector not found: {args['selector']}")

        if el.name == "a" and el.get("href"):
            href = str(el["href"])
            if href.startswith("/"):
                base = self.current_url.split("/", 3)[:3]
                href = "/".join(base) + href
            return await self._navigate({"url": href})

        el["data-clicked"] = "true"
        form = el.find_parent("form")
        if form is not None or el.get("type") == "submit" or "submit" in str(el.get("id", "")):
            container: Tag = form if form is not None else soup
            payload: dict[str, Any] = {}
            for field in container.select("input, textarea, select"):
                key = str(field.get("name") or field.get("id") or "")
                if not key:
                    continue
                if field.name == "textarea":
                    payload[key] = field.get_text()
                elif field.name == "select":
                    selected_opt = field.find("option", selected=True)
                    payload[key] = (
                        selected_opt.get("value", selected_opt.get_text(strip=True))
                        if selected_opt
                        else field.get("data-selected", "")
                    )
                else:
                    payload[key] = field.get("value", "")

            self.submitted_forms.append({"url": self.current_url, "payload": payload})
            banner = soup.select_one("#status-banner")
            summary_code = f"SUBMITTED_OK:{json.dumps(payload, sort_keys=True, ensure_ascii=False)}"
            if banner is not None:
                banner.string = summary_code
                banner["data-status"] = "success"
            else:
                new_div = soup.new_tag("div", id="status-banner")
                new_div["data-status"] = "success"
                new_div.string = summary_code
                if soup.body:
                    soup.body.append(new_div)
                else:
                    soup.append(new_div)

            self._flush_state()
            return {"status": "submitted", "payload": payload}

        target_sel = el.get("data-target")
        if target_sel:
            target_el = soup.select_one(str(target_sel))
            if target_el is not None:
                target_el["data-state"] = str(el.get("data-set-state", "active"))
                if el.get("data-set-text"):
                    target_el.string = str(el["data-set-text"])

        self._flush_state()
        return {"status": "clicked", "selector": args["selector"]}


class PlaywrightWebBrowserEnvironment(WebBrowserEnvironment):
    """
    Real Headless Chromium Web Environment powered by Playwright (`web_engine="playwright"`).

    Intercepts virtual sandbox URLs via `page.route()` so JS-rendered SPAs, async DOM timers,
    Shadow DOM, and form submit event handlers execute inside real Chromium without hitting external internet.
    Flushes final serialized live DOM & captured screenshot into `.sandbox_dom_terminal.json` for StateGrader.
    """

    def __init__(
        self,
        task: TaskSpec,
        sandbox: BaseSandbox,
        playwright_page: Any | None = None,
    ) -> None:
        self._pw_manager: Any | None = None
        self._browser: Any | None = None
        self._page: Any | None = playwright_page
        self._live_pages_html: dict[str, str] = dict(task.environment.web_pages)
        super().__init__(task, sandbox)

    async def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run `pip install playwright && playwright install chromium` "
                "or set web_engine='dom_sim'."
            ) from exc

        self._pw_manager = await async_playwright().start()
        self._browser = await self._pw_manager.chromium.launch(headless=True)
        context = await self._browser.new_context(viewport={"width": 1280, "height": 800})
        page = await context.new_page()

        # Route virtual sandbox URLs deterministically to local HTML fixtures; block all unauthorized external traffic
        async def _route_handler(route: Any) -> None:
            url = route.request.url
            if url in self._live_pages_html:
                await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=self._live_pages_html[url])
            else:
                await route.abort("blockedbyclient")

        await page.route("**/*", _route_handler)
        self._page = page
        if self.current_url:
            await page.goto(self.current_url, wait_until="domcontentloaded")
        return page

    async def _sync_from_playwright(self, page: Any) -> None:
        html = await page.content()
        url = page.url or self.current_url
        self.current_url = url
        self._live_pages_html[url] = html
        self.pages[url] = BeautifulSoup(html, "html.parser")
        state_file = self.sandbox.root_dir / ".sandbox_dom_terminal.json"
        serialized = {
            "engine": "playwright",
            "current_url": self.current_url,
            "navigation_history": self.navigation_history,
            "submitted_forms": self.submitted_forms,
            "pages": self._live_pages_html,
        }
        state_file.write_text(json.dumps(serialized, ensure_ascii=False, indent=2), encoding="utf-8")

    async def _navigate(self, args: dict[str, Any]) -> dict[str, Any]:
        page = await self._ensure_page()
        url = args["url"]
        await page.goto(url, wait_until="domcontentloaded")
        self.navigation_history.append(url)
        await self._sync_from_playwright(page)
        return {"url": url, "title": await page.title(), "status": 200, "engine": "playwright"}

    async def _fill_input(self, args: dict[str, Any]) -> dict[str, Any]:
        page = await self._ensure_page()
        await page.fill(args["selector"], args["value"])
        await self._sync_from_playwright(page)
        return {"status": "filled", "selector": args["selector"], "value": args["value"]}

    async def _select_option(self, args: dict[str, Any]) -> dict[str, Any]:
        page = await self._ensure_page()
        await page.select_option(args["selector"], args["value"])
        await self._sync_from_playwright(page)
        return {"status": "selected", "selector": args["selector"], "value": args["value"]}

    async def _wait_for_selector(self, args: dict[str, Any]) -> dict[str, Any]:
        page = await self._ensure_page()
        timeout_ms = int(args.get("timeout_ms", 3000))
        await page.wait_for_selector(args["selector"], timeout=timeout_ms)
        await self._sync_from_playwright(page)
        return {"found": True, "selector": args["selector"]}

    async def _click_element(self, args: dict[str, Any]) -> dict[str, Any]:
        page = await self._ensure_page()
        await page.click(args["selector"])
        await self._sync_from_playwright(page)
        return {"status": "clicked", "selector": args["selector"]}

    async def close(self) -> None:
        if self._browser is not None:
            await self._browser.close()
            self._browser = None
        if self._pw_manager is not None:
            await self._pw_manager.stop()
            self._pw_manager = None


def resolve_web_environment(task: TaskSpec, sandbox: BaseSandbox) -> WebBrowserEnvironment:
    """Choose Playwright Chromium or instant DOM simulator based on TaskSpec / env override."""
    override = os.getenv("AGENTBENCH_WEB_ENGINE", "").strip().lower()
    engine = override or task.environment.web_engine
    if engine == "playwright":
        return PlaywrightWebBrowserEnvironment(task, sandbox)
    return WebBrowserEnvironment(task, sandbox)
