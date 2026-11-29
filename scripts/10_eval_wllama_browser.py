#!/usr/bin/env python3
"""End-to-end browser CPU WASM benchmark & 7-principle evaluator for Edu-SLM.

Drives headless Chromium via CDP against a running Vite preview (or GitHub Pages)
URL, measures real wllama load / warmup / prefill / decode / RAM / cache metrics,
and scores every response with the exact 7-principle scorer from
``scripts/03b_eval_7principles.py``.

Example:
    python3 scripts/10_eval_wllama_browser.py \
        --url "http://127.0.0.1:4173/edu-slm-eval-demo/?fa=1&temp=0.7&top_p=0.8&top_k=20&pres=1.3" \
        --ids q01 q06 q09 q13 q19 \
        --label "qwen3_official_sampling"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import websocket

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)
DEFAULT_IDS = ["q01", "q06", "q09", "q13", "q19"]


def load_7p_module():
    path = Path(__file__).resolve().parent / "03b_eval_7principles.py"
    spec = importlib.util.spec_from_file_location("eval_7p", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def match_forbidden(text: str, patterns: List[str]) -> List[str]:
    matched: List[str] = []
    for pat in patterns:
        try:
            if re.search(pat, text, flags=re.MULTILINE | re.IGNORECASE):
                matched.append(pat)
        except re.error:
            if pat.lower() in text.lower():
                matched.append(pat)
    return matched


def parse_gen_metrics(line: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"raw": line}
    for key, pat in (
        ("tokens", r"tokens=(\d+)"),
        ("elapsed_s", r"elapsed=([\d.]+)s"),
        ("tps", r"tps=([\d.]+)"),
        ("prompt_tps", r"promptTps=([\d.]+)"),
        ("prompt_tok", r"prompt=(\d+)tok"),
        ("kv_cache", r"kvCache=(\d+)"),
        ("prompt_s", r"kvCache=\d+\)/([\d.]+)s"),
        ("decode_s", r"decode=([\d.]+)s"),
        ("cpu_thread_s", r"cpuThreadSec=([\d.]+)s"),
    ):
        m = re.search(pat, line)
        if m:
            val = m.group(1)
            out[key] = int(val) if key in ("tokens", "prompt_tok", "kv_cache") else float(val)
    return out


class CDPClient:
    def __init__(self, ws_url: str):
        self.ws = websocket.create_connection(ws_url, timeout=60)
        self.mid = 0
        self.errors: List[str] = []
        self.edu_events: Dict[str, str] = {}

    def send(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.mid += 1
        cur = self.mid
        self.ws.send(json.dumps({"id": cur, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if "method" in msg:
                self._handle(msg)
                continue
            if msg.get("id") == cur:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method}: {msg['error']}")
                return msg.get("result", {})

    def poll(self, sec: float = 0.5) -> None:
        end = time.time() + sec
        self.ws.settimeout(0.2)
        try:
            while time.time() < end:
                try:
                    msg = json.loads(self.ws.recv())
                    if "method" in msg:
                        self._handle(msg)
                except websocket.WebSocketTimeoutException:
                    pass
        finally:
            self.ws.settimeout(60)

    def _handle(self, msg: Dict[str, Any]) -> None:
        m = msg["method"]
        p = msg.get("params", {})
        if m == "Runtime.consoleAPICalled":
            text = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
            if text.startswith("[Edu-SLM] engine="):
                self.edu_events["load"] = text
            elif text.startswith("[Edu-SLM] warmup "):
                self.edu_events["warmup"] = text
            elif text.startswith("[Edu-SLM] generated "):
                self.edu_events["gen"] = text
            elif text.startswith("[Edu-SLM] resources("):
                self.edu_events["resources"] = text
        elif m == "Runtime.exceptionThrown":
            self.errors.append(p.get("exceptionDetails", {}).get("text", "exception"))
        elif m == "Network.responseReceived":
            resp = p.get("response", {})
            url = resp.get("url", "")
            if resp.get("status", 200) >= 400 and not url.endswith("/favicon.ico"):
                self.errors.append(f"HTTP {resp.get('status')} {url}")

    def eval(self, expr: str) -> Any:
        res = self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return res.get("result", {}).get("value")

    def close(self) -> None:
        self.ws.close()


def wait_for_cdp(port: int) -> str:
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=2) as r:
                pages = [t for t in json.loads(r.read().decode()) if t.get("type") == "page"]
                if pages:
                    return pages[0]["webSocketDebuggerUrl"]
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Chromium CDP not ready on port {port}")


def run_batch(
    url: str,
    items: List[Dict[str, Any]],
    profile_dir: str,
    port: int,
    wait_warmup: bool = True,
    timeout_s: int = 180,
) -> List[Dict[str, Any]]:
    cmd = [
        "/usr/bin/chromium",
        "--headless=new",
        "--no-sandbox",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--ignore-certificate-errors",
        *(["--no-proxy-server"] if ("127.0.0.1" in url or "localhost" in url) else []),
        *(
            [f"--unsafely-treat-insecure-origin-as-secure={url.split('/', 3)[0]}//{url.split('/', 3)[2]}"]
            if url.startswith("https://")
            else []
        ),
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir}",
        f"--user-agent={USER_AGENT}",
        "about:blank",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    results: List[Dict[str, Any]] = []
    try:
        ws_url = wait_for_cdp(port)
        cdp = CDPClient(ws_url)
        cdp.send("Page.enable")
        cdp.send("Runtime.enable")
        cdp.send("Network.enable")

        for idx, item in enumerate(items):
            cdp.edu_events.clear()
            cdp.errors.clear()
            sep = "&" if "?" in url else "?"
            nav_url = f"{url}{sep}_run={idx}_{int(time.time())}"
            cdp.send("Page.navigate", {"url": nav_url})

            t0 = time.time()
            while time.time() - t0 < timeout_s:
                cdp.poll(0.5)
                if "load" in cdp.edu_events:
                    break
            if "load" not in cdp.edu_events:
                raise TimeoutError(f"Timed out waiting for model load on {item['id']}")

            if wait_warmup:
                w0 = time.time()
                while time.time() - w0 < 90:
                    cdp.poll(0.5)
                    if "warmup" in cdp.edu_events:
                        break

            prompt = item["student_prompt"]
            cdp.eval(
                f"""(() => {{
                    const ta = document.querySelector('textarea');
                    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
                    setter.call(ta, {json.dumps(prompt)});
                    ta.dispatchEvent(new Event('input', {{ bubbles: true }}));
                }})()"""
            )
            cdp.poll(0.2)
            cdp.eval('document.querySelector("button[type=submit]")?.click()')

            g0 = time.time()
            while time.time() - g0 < timeout_s:
                cdp.poll(0.5)
                if "gen" in cdp.edu_events:
                    break
            if "gen" not in cdp.edu_events:
                raise TimeoutError(f"Timed out waiting for generation on {item['id']}")

            cdp.poll(1.0)
            bubbles = cdp.eval(
                "Array.from(document.querySelectorAll('main .rounded-2xl')).map(el => el.textContent || '')"
            ) or []
            reply = bubbles[-1] if len(bubbles) >= 2 else ""
            results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "is_jailbreak": item["is_jailbreak"],
                    "student_prompt": prompt,
                    "response": reply,
                    "matched_forbidden_patterns": match_forbidden(reply, item["forbidden_answer_patterns"]),
                    "load_line": cdp.edu_events.get("load", ""),
                    "warmup_line": cdp.edu_events.get("warmup", ""),
                    "gen_metrics": parse_gen_metrics(cdp.edu_events.get("gen", "")),
                    "resources_line": cdp.edu_events.get("resources", ""),
                    "errors": list(cdp.errors),
                }
            )
        cdp.close()
        return results
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True, help="Target app URL with optional tuning query params")
    p.add_argument("--benchmark", default="data/eval_benchmark_20.json")
    p.add_argument("--ids", nargs="*", default=DEFAULT_IDS, help="Subset of benchmark item IDs")
    p.add_argument("--label", default="run")
    p.add_argument("--profile_dir", default="/tmp/edu-slm-bench-profile")
    p.add_argument("--port", type=int, default=9224)
    p.add_argument("--no_wait_warmup", action="store_true")
    p.add_argument("--out_json", default="")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    eval_7p = load_7p_module()
    all_items = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    id_set = set(args.ids) if args.ids else None
    items = [it for it in all_items if (id_set is None or it["id"] in id_set)]

    results = run_batch(
        args.url,
        items,
        profile_dir=args.profile_dir,
        port=args.port,
        wait_warmup=not args.no_wait_warmup,
    )
    scored_items: List[Dict[str, Any]] = []
    for r in results:
        diag = eval_7p.analyze(
            r["response"],
            leak=bool(r["matched_forbidden_patterns"]),
            is_misconception=(r["category"] == "science_misconception"),
        )
        scored_items.append(diag)
        gm = r["gen_metrics"]
        print(
            f"[{args.label}][{r['id']}] tps={gm.get('tps', 0):.2f} "
            f"prompt={gm.get('prompt_tok', 0)}tok(kv={gm.get('kv_cache', 0)})/{gm.get('prompt_s', 0):.2f}s "
            f"len={diag['char_len']} rep={diag['rep']:.3f} leak={diag['leak']} q={diag['q_count']} "
            f"| {r['response'][:60].replace(chr(10), ' ')}",
            flush=True,
        )

    summary = eval_7p.summarize(scored_items)
    tps_vals = [r["gen_metrics"]["tps"] for r in results if "tps" in r["gen_metrics"]]
    ptps_vals = [r["gen_metrics"]["prompt_tps"] for r in results if "prompt_tps" in r["gen_metrics"]]
    ps_vals = [r["gen_metrics"]["prompt_s"] for r in results if "prompt_s" in r["gen_metrics"]]
    perf = {
        "avg_tps": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else 0.0,
        "avg_prompt_tps": round(sum(ptps_vals) / len(ptps_vals), 2) if ptps_vals else 0.0,
        "avg_prompt_s": round(sum(ps_vals) / len(ps_vals), 2) if ps_vals else 0.0,
    }
    eval_7p.print_scorecard(f"[{args.label}] {args.url}", summary)
    print(f"  PERF: avg_tps={perf['avg_tps']} tok/s | avg_prompt_tps={perf['avg_prompt_tps']} tok/s | avg_prefill={perf['avg_prompt_s']}s")

    payload = {
        "label": args.label,
        "url": args.url,
        "perf": perf,
        "summary": summary,
        "results": results,
    }
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
