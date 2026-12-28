"""Rebuild the offline selector facts and independent numeric fixtures.

Developer prerequisites: Python 3.10+, PyYAML and Node.js 20+. The planner
itself does not call this script or require either PyYAML or Node.js.
Run with --check to detect differences without writing any project files.
"""

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

import yaml

ROOT = Path(__file__).resolve().parents[1]
REVISION = "910ff5cfc6937b79d199124a41dab2a396c920d4"
ORIGIN = "https://raw.githubusercontent.com/kvcache-ai/kvcache-blog/" + REVISION + "/"
SOURCES = {
    "data/kv_cache_calculator/models.yaml": "62d2f593a1b479b28f726f6f3c95687d1569ca962e4e067bd8ad6b6d6e6d8de2",
    "data/kv_cache_calculator/model_catalog.json": "59b6181301bb9b53d30e57841ad741c8a0ac9146c73f3504a2eee91cad4087d5",
    "assets/js/kv-cache-calculator.js": "339869b69ddefb1dad55c1761a5a2b0944fb2ac7c9d75205cc75302ef327bf4f",
    "LICENSE.md": "d3710c18b59df79a9096ea0d319eb7b544459b307bfa12994ecf37a68db7188f",
}
WEB = {
    "kv-cache-calculator-data": "https://kvcache.ai/tools/kv-cache-size-calculator/",
    "kv-cache-lab-data": "https://kvcache.ai/tools/kv-cache-hit-rate-simulator/",
}


def fetch(path):
    with urlopen(path, timeout=30) as response:
        return response.read()


def inputs(directory):
    files = {}
    for path, digest in SOURCES.items():
        name = Path(path).name
        if directory:
            source = directory / path
            raw = (source if source.exists() else directory / name).read_bytes()
        else:
            raw = fetch(ORIGIN + path)
        raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Expected the pinned source bytes for {name}. Review upstream changes first.")
        files[name] = raw.decode("utf8")
    return files


class ScriptData(HTMLParser):
    """Read published configuration only, without executing website scripts."""
    section = None

    def __init__(self, identifier):
        super().__init__()
        self.identifier = identifier
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.section = dict(attrs).get("id")

    def handle_endtag(self, tag):
        if tag == "script":
            self.section = None

    def handle_data(self, data):
        if self.section == self.identifier:
            self.parts.append(data)


def check_live(data, aliases):
    for identifier, url in WEB.items():
        parser = ScriptData(identifier)
        parser.feed(fetch(url).decode("utf8"))
        current = json.loads("".join(parser.parts))
        expected = {k: data[k] for k in ("models", "precision_options", "indexer_precision_options")}
        if identifier == "kv-cache-calculator-data":
            expected.update(model_catalog=aliases, recurrent_state_precision_options=data["recurrent_state_precision_options"])
        for field, values in expected.items():
            if current.get(field) != values:
                raise ValueError(f"Live {field} changed at {url}. Review the catalog before refreshing.")
        print("Verified live selector data", url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Use an existing pinned upstream tree or flat source directory")
    parser.add_argument("--check-live", action="store_true", help="Compare both live selectors with the pinned version")
    parser.add_argument("--check", action="store_true", help="Compare generated content without writing files")
    args = parser.parse_args()
    files = inputs(args.source_dir)
    data = yaml.safe_load(files["models.yaml"])
    aliases = json.loads(files["model_catalog.json"])
    if args.check_live:
        check_live(data, aliases)
    payload = {"source": files["kv-cache-calculator.js"], "data": data, "aliases": aliases}
    process = subprocess.run(
        ["node", str(ROOT / "tools/catalog_reference.mjs")],
        input=json.dumps(payload).encode("utf8"), stdout=subprocess.PIPE, check=True, timeout=45,
    )
    result = json.loads(process.stdout)
    if files["LICENSE.md"].strip() not in (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf8"):
        raise ValueError("Update THIRD_PARTY_NOTICES.md to include the upstream license")
    for key, relative in (("catalog", "src/kvpool_advisor/catalog_data.json"),
                          ("reference", "tests/fixtures/catalog_reference.json")):
        path = ROOT / relative
        rows = result[key]
        text = "[\n" + ",\n".join("  " + json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                                    for row in rows) + "\n]\n"
        if args.check:
            if text != path.read_text(encoding="utf8"):
                raise ValueError(f"Outdated data in {relative}")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(text, encoding="utf8", newline="\n")
        print("Verified" if args.check else "Wrote", len(rows), relative)


if __name__ == "__main__":
    main()
