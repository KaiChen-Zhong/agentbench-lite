"""Web Browser Scenario Environment (stateful DOM tree + form interaction & selector engine)."""

from __future__ import annotations

import json
from typing import Any

from bs4 import BeautifulSoup, Tag

from agentbench.environments.base import BaseTaskEnvironment, ToolDefinition
from agentbench.sandbox.base import BaseSandbox
from agentbench.schemas.task import TaskSpec


class WebBrowserEnvironment(BaseTaskEnvironment):
    """
    Deterministic multi-page DOM interaction engine.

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

        # 1. Anchor navigation
        if el.name == "a" and el.get("href"):
            href = str(el["href"])
            if href.startswith("/"):
                base = self.current_url.split("/", 3)[:3]
                href = "/".join(base) + href
            return await self._navigate({"url": href})

        # 2. Form submission or interactive action button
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
            # Update or inject `#status-banner` on page to reflect submission in DOM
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

        # 3. Custom toggle / action attribute (`data-target-status`)
        target_sel = el.get("data-target")
        if target_sel:
            target_el = soup.select_one(str(target_sel))
            if target_el is not None:
                target_el["data-state"] = str(el.get("data-set-state", "active"))
                if el.get("data-set-text"):
                    target_el.string = str(el["data-set-text"])

        self._flush_state()
        return {"status": "clicked", "selector": args["selector"]}
