"""Local review of matched GRPO examples. Feedback stays outside the training files."""

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ..core import digest
from ..text_review import grade_draft, rewriter_rows, writing_rows
from . import reward
from .dataset import format_reference_explanation, format_window_prompt, load_processed_windows


def review_rows(root):
    if (
        not (root / "sft/grpo_prompts.jsonl").exists()
        and not (root / "sft/export_receipt.json").exists()
    ):
        return []
    version = hashlib.sha256(Path(reward.__file__).read_bytes()).hexdigest()
    prompts = [
        json.loads(line) for line in (root / "sft/grpo_prompts.jsonl").read_text().splitlines()
    ]
    receipt = json.loads((root / "sft/export_receipt.json").read_text())
    if digest(prompts) != receipt["grpo_prompts"]["sha256"]:
        raise ValueError("GRPO export changed")
    train = {w["id"]: w for w in load_processed_windows(root / "processed", "train")}
    groups = defaultdict(list)
    rows = []
    for prompt in prompts:
        w = train[prompt["id"]]
        if (
            w["split"] != "train"
            or format_window_prompt(w) != prompt["messages"][1]["content"]
            or any(prompt[key] != w[key] for key in ("components", "wear_band", "sensor_zscores"))
        ):
            raise ValueError(f"Stale GRPO prompt {w['id']}")
        row = {
            **prompt,
            "reference": format_reference_explanation(w),
            "theta": w["net_theta"],
            "flight": w["flight_means"],
            "cycle": w["cycle"],
            "unit": w["unit"],
            "dataset": w["dataset"],
        }
        row["hash"] = digest(row)
        row["version"] = version
        row["grade"] = reward.score_engine_explanation(w, row["reference"])
        groups[digest([w["flight_means"], w["flight_stds"]])].append(row)
        rows.append(row)
    for group in groups.values():
        for row in group:
            row["matches"] = [r["id"] for r in group if r["components"] != row["components"]]
            if not row["matches"]:
                raise ValueError(f"No comparison for {row['id']}")
    return rows


class Feedback:
    def __init__(self, path, rows):
        self.path = path
        self.rows = {r["id"]: r for r in rows}
        self.latest = {}
        if path.exists():
            for line in path.read_text().splitlines():
                item = json.loads(line)
                if self.rows.get(item["id"], {}).get("hash") == item["hash"] and (
                    not item.get("comparison")
                    or self.rows.get(item["comparison"], {}).get("hash") == item["comparison_hash"]
                ):
                    self.latest[item["id"]] = item

    def save(self, item):
        if not isinstance(item, dict) or not all(
            isinstance(item.get(k), str) for k in ("id", "hash", "verdict", "note")
        ):
            raise ValueError("Invalid feedback")
        row = self.rows.get(item["id"])
        if (
            not row
            or row["hash"] != item["hash"]
            or item.get("comparison") not in row.get("matches", [None])
        ):
            raise ValueError("Case changed. Reload the page.")
        note = item["note"].strip()
        if (
            item["verdict"] not in ("accept", "flag", "unsure")
            or (not note and item["verdict"] == "flag")
            or len(note) > 4000
        ):
            raise ValueError("Choose a verdict and explain any flag.")
        entry = {
            "id": row["id"],
            "hash": row["hash"],
            "verdict": item["verdict"],
            "note": note,
            "time": datetime.now(UTC).isoformat(),
        }
        if "matches" in row:
            entry.update(
                comparison=item["comparison"], comparison_hash=self.rows[item["comparison"]]["hash"]
            )
        if "prompt" in row:
            draft = item.get("draft", "")
            entry.update(draft=draft, grade=grade_draft(row, draft), version=row["version"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(entry) + "\n")
        self.latest[row["id"]] = entry
        return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--root", type=Path, default=Path("artifacts/engine-health"))
    parser.add_argument("--feedback", type=Path)
    args = parser.parse_args()
    path = args.feedback or args.root / "feedback.jsonl"
    databases = {"": Feedback(path, review_rows(args.root))}
    for name, loader in (("writing", writing_rows), ("rewriter", rewriter_rows)):
        databases[name] = Feedback(path.with_name(name + "-" + path.name), loader())
    host = f"127.0.0.1:{args.port}"

    class Handler(BaseHTTPRequestHandler):
        def route(self):
            name, _, action = self.path.removeprefix("/").rpartition("/")
            return databases.get(name), action

        def reply(self, body, mime="application/json", status=200):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(403)
            db, action = self.route()
            if db is None:
                return self.send_error(404)
            if action == "":
                self.reply(Path(__file__).with_name("review.html").read_bytes(), "text/html")
            elif action == "cases":
                self.reply({"rows": list(db.rows.values()), "feedback": db.latest})
            elif action == "feedback.jsonl":
                self.reply(
                    db.path.read_bytes() if db.path.exists() else b"", "application/x-ndjson"
                )
            else:
                self.send_error(404)

        def do_POST(self):
            db, action = self.route()
            if (
                db is None
                or action not in ("feedback", "grade")
                or self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 128000:
                    raise ValueError("Invalid request size")
                item = json.loads(self.rfile.read(size))
                if action == "grade":
                    if (
                        db is not databases["writing"]
                        or not isinstance(item, dict)
                        or not isinstance(item.get("id"), str)
                    ):
                        raise ValueError("Invalid draft")
                    row = db.rows.get(item["id"])
                    if not row or row["hash"] != item.get("hash"):
                        raise ValueError("Reload the case")
                    self.reply(grade_draft(row, item.get("draft")))
                else:
                    self.reply(db.save(item))
            except ValueError as exc:
                self.reply({"error": str(exc)}, status=400)

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
