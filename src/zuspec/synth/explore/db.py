"""Exploration database v0 (exploration.md §5 "Exploration database").

Tables ``design``, ``variant`` and ``evaluation`` in SQLite (WAL mode, one
writer process, local disk). An evaluation is one tool run at one fidelity
rung; its primary key is the *evaluation key*: a SHA-256 over everything
that decides the run's result, computed before any tool runs, so a caller
can look the key up and skip the tools on a hit.

Key inputs (``KEY_FIELDS``; canonical JSON, sorted keys):

- ``rtl_sha256``     hash of the evaluated RTL (``sha256_rtl``)
- ``fidelity``       rung name (F1, F2, F3, ...)
- ``platform``       PDK name ("generic" for F1)
- ``liberty_sha256`` hash of the liberty files read (empty-input hash if none)
- ``constraints``    ``{"clock_period_ps": .., "sdc_sha256": ..}``
- ``knobs``          tool settings that change the result (dict)
- ``tools``          tool name -> version string
- ``flow_sha256``    hash of the evaluation flow (task scripts, flow file)
- ``seed``           perturbation seed (0 = unperturbed)

The platform and liberty hashes are in the key on purpose: the dfm run
directory is shared between PDKs, so the database must not trust it.

After a run, ``add_evaluation`` checks the qor.json run record against the
key inputs (``check_record``) and refuses a record that disagrees, which
catches a stale run directory being read back.

CLI::

    python -m zuspec.synth.explore.db --db explore/db/explore.sqlite \\
        import <qor.json> --rtl <dir-or-files> [--seed N]
    python -m zuspec.synth.explore.db --db ... list
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sqlite3
import sys
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_VERSION = 1

KEY_FIELDS = ("rtl_sha256", "fidelity", "platform", "liberty_sha256",
              "constraints", "knobs", "tools", "flow_sha256", "seed")

# Metrics copied from qor.json into columns (the full document is kept too).
METRIC_COLUMNS = ("cell_area_um2", "cell_count", "ff_count", "wns_ps",
                  "tns_ps", "min_period_ps", "achieved_period_ps",
                  "logic_depth", "clock_target_ps")

_DDL = """
CREATE TABLE IF NOT EXISTS meta (
    name  TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS design (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL,
    ir_sha256  TEXT NOT NULL DEFAULT '',
    UNIQUE (name, ir_sha256)
);
CREATE TABLE IF NOT EXISTS variant (
    id           INTEGER PRIMARY KEY,
    design_id    INTEGER NOT NULL REFERENCES design(id),
    space_sha256 TEXT NOT NULL DEFAULT '',
    choices      TEXT NOT NULL DEFAULT '{}',
    rtl_sha256   TEXT NOT NULL,
    capability   TEXT NOT NULL DEFAULT '{}',
    UNIQUE (design_id, space_sha256, choices)
);
CREATE TABLE IF NOT EXISTS evaluation (
    key          TEXT PRIMARY KEY,
    variant_id   INTEGER NOT NULL REFERENCES variant(id),
    fidelity     TEXT NOT NULL,
    platform     TEXT NOT NULL,
    seed         INTEGER NOT NULL DEFAULT 0,
    status       TEXT NOT NULL,
    failed_stage TEXT,
    %s,
    runtime_s    REAL,
    inputs       TEXT NOT NULL,
    qor          TEXT NOT NULL,
    created      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS evaluation_variant ON evaluation(variant_id, fidelity, platform);
CREATE TABLE IF NOT EXISTS space (
    id      INTEGER PRIMARY KEY,
    design  TEXT NOT NULL,
    sha256  TEXT NOT NULL,
    doc     TEXT NOT NULL,
    UNIQUE (design, sha256)
);
CREATE TABLE IF NOT EXISTS illegal (
    space_sha256 TEXT NOT NULL,
    choices      TEXT NOT NULL,
    stage        TEXT NOT NULL,
    message      TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (space_sha256, choices)
);
CREATE TABLE IF NOT EXISTS study (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    design     TEXT NOT NULL,
    pdk        TEXT NOT NULL,
    period_ps  INTEGER NOT NULL,
    target     TEXT NOT NULL DEFAULT '{}',
    algorithm  TEXT NOT NULL,
    seed       INTEGER NOT NULL DEFAULT 0,
    budget     TEXT NOT NULL DEFAULT '{}',
    state      TEXT NOT NULL,
    result     TEXT NOT NULL DEFAULT '{}',
    created    TEXT NOT NULL,
    updated    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trial (
    id         INTEGER PRIMARY KEY,
    study_id   INTEGER NOT NULL REFERENCES study(id),
    n          INTEGER NOT NULL,
    choices    TEXT NOT NULL,
    variant    TEXT NOT NULL DEFAULT '',
    state      TEXT NOT NULL,
    result     TEXT NOT NULL DEFAULT '{}',
    cost_s     REAL NOT NULL DEFAULT 0,
    evals      TEXT NOT NULL DEFAULT '[]',
    created    TEXT NOT NULL,
    UNIQUE (study_id, n)
);
""" % ",\n    ".join("%s REAL" % c for c in METRIC_COLUMNS)


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_rtl(paths: Iterable[str]) -> str:
    """Hash RTL sources: each file's base name and contents, sorted by base
    name. Directories contribute their *.v / *.sv / *.svh files. The
    directory a file sits in is not hashed (copies hash the same)."""
    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            for n in os.listdir(p):
                if n.endswith((".v", ".sv", ".svh", ".vh")):
                    files.append(os.path.join(p, n))
        else:
            files.append(p)
    h = hashlib.sha256()
    for f in sorted(files, key=lambda x: (os.path.basename(x), x)):
        with open(f, "rb") as fp:
            data = fp.read()
        h.update(os.path.basename(f).encode() + b"\0")
        h.update(str(len(data)).encode() + b"\0")
        h.update(data)
    return h.hexdigest()


def eval_key(inputs: Dict[str, Any]) -> str:
    """Evaluation key: SHA-256 of the canonical JSON of the KEY_FIELDS."""
    missing = [f for f in KEY_FIELDS if f not in inputs]
    if missing:
        raise ValueError("evaluation key inputs missing: %s" % ", ".join(missing))
    extra = [f for f in inputs if f not in KEY_FIELDS]
    if extra:
        raise ValueError("unknown evaluation key inputs: %s" % ", ".join(extra))
    return hashlib.sha256(canonical_json(inputs).encode()).hexdigest()


def inputs_from_qor(qor: Dict[str, Any], rtl_sha256: str, seed: int = 0) -> Dict[str, Any]:
    """Key inputs read back from a qor.json run record. For importing loose
    qor.json files; a driver that wants to skip tools computes the same
    fields before running (it must not need the qor.json)."""
    run = qor.get("run") or {}
    cons = run.get("constraints") or {}
    return {
        "rtl_sha256": rtl_sha256,
        "fidelity": run.get("fidelity") or "",
        "platform": run.get("platform") or qor.get("platform") or "",
        "liberty_sha256": run.get("liberty_sha256") or "",
        "constraints": {"clock_period_ps": cons.get("clock_period_ps"),
                        "sdc_sha256": cons.get("sdc_sha256", "")},
        "knobs": dict(run.get("knobs") or {}),
        "tools": dict(run.get("tools") or {}),
        "flow_sha256": run.get("script_sha256") or "",
        "seed": int(seed),
    }


def check_record(qor: Dict[str, Any], inputs: Dict[str, Any]) -> List[str]:
    """Differences between a qor.json run record and the key inputs it is
    to be stored under. Tool versions and flow hash are not compared (a
    driver may name them differently from the task); identity fields are."""
    got = inputs_from_qor(qor, inputs["rtl_sha256"], inputs["seed"])
    diffs = []
    for f in ("fidelity", "platform", "liberty_sha256"):
        if got[f] != inputs[f]:
            diffs.append("%s: record %r, key %r" % (f, got[f], inputs[f]))
    for f in ("clock_period_ps", "sdc_sha256"):
        want = inputs["constraints"].get(f)
        have = got["constraints"].get(f)
        if want not in (None, "") and have != want:
            diffs.append("constraints.%s: record %r, key %r" % (f, have, want))
    return diffs


class ExploreDB:
    """One SQLite exploration database. Use one writer process."""

    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            d = os.path.dirname(os.path.abspath(path))
            os.makedirs(d, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(_DDL)
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(variant)")]
        if "capability" not in cols:   # additive column (phase 1b), no version bump
            self.conn.execute("ALTER TABLE variant ADD COLUMN capability "
                              "TEXT NOT NULL DEFAULT '{}'")
            self.conn.commit()
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(study)")]
        if "pid" not in cols:          # additive columns (phase 2b): who runs the study
            self.conn.execute("ALTER TABLE study ADD COLUMN pid INTEGER")
            self.conn.execute("ALTER TABLE study ADD COLUMN host TEXT NOT NULL DEFAULT ''")
            self.conn.commit()
        row = self.conn.execute(
            "SELECT value FROM meta WHERE name='schema_version'").fetchone()
        if row is None:
            self.conn.execute("INSERT INTO meta VALUES ('schema_version', ?)",
                              (str(SCHEMA_VERSION),))
            self.conn.commit()
        elif int(row[0]) != SCHEMA_VERSION:
            raise RuntimeError("%s: schema version %s, expected %d"
                               % (path, row[0], SCHEMA_VERSION))

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # -- design / variant ------------------------------------------------
    def design(self, name: str, ir_sha256: str = "") -> int:
        c = self.conn
        c.execute("INSERT OR IGNORE INTO design(name, ir_sha256) VALUES (?, ?)",
                  (name, ir_sha256))
        c.commit()
        return c.execute("SELECT id FROM design WHERE name=? AND ir_sha256=?",
                         (name, ir_sha256)).fetchone()[0]

    def variant(self, design_id: int, rtl_sha256: str,
                choices: Optional[Dict[str, Any]] = None,
                space_sha256: str = "",
                capability: Optional[Dict[str, Any]] = None) -> int:
        """Variant id; capability (latency_cycles, throughput, ..) is stored
        or updated when given."""
        ch = canonical_json(choices or {})
        cap = canonical_json(capability) if capability else None
        c = self.conn
        row = c.execute("SELECT id, rtl_sha256 FROM variant WHERE design_id=? "
                        "AND space_sha256=? AND choices=?",
                        (design_id, space_sha256, ch)).fetchone()
        if row is not None:
            if row["rtl_sha256"] != rtl_sha256:
                raise ValueError("variant %d (choices %s) already has RTL %s, not %s"
                                 % (row["id"], ch, row["rtl_sha256"][:12], rtl_sha256[:12]))
            if cap is not None:
                c.execute("UPDATE variant SET capability=? WHERE id=?", (cap, row["id"]))
                c.commit()
            return row["id"]
        cur = c.execute("INSERT INTO variant(design_id, space_sha256, choices, "
                        "rtl_sha256, capability) VALUES (?, ?, ?, ?, ?)",
                        (design_id, space_sha256, ch, rtl_sha256, cap or "{}"))
        c.commit()
        return cur.lastrowid

    # -- space -----------------------------------------------------------
    def add_space(self, design: str, sha256: str, doc: Dict[str, Any]) -> int:
        c = self.conn
        c.execute("INSERT OR IGNORE INTO space(design, sha256, doc) VALUES (?, ?, ?)",
                  (design, sha256, canonical_json(doc)))
        c.commit()
        return c.execute("SELECT id FROM space WHERE design=? AND sha256=?",
                         (design, sha256)).fetchone()[0]

    def add_illegal(self, space_sha256: str, choices: Dict[str, Any],
                    stage: str, message: str = "") -> None:
        self.conn.execute("INSERT OR REPLACE INTO illegal VALUES (?, ?, ?, ?)",
                          (space_sha256, canonical_json(choices), stage, message))
        self.conn.commit()

    def illegal(self, space_sha256: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM illegal WHERE space_sha256=?",
                                 (space_sha256,)).fetchall()
        return [dict(r, choices=json.loads(r["choices"])) for r in rows]

    # -- evaluation ------------------------------------------------------
    def lookup(self, key: str) -> Optional[Dict[str, Any]]:
        """The stored evaluation for a key, or None. The result has the
        columns plus 'qor' and 'inputs' parsed."""
        row = self.conn.execute("SELECT * FROM evaluation WHERE key=?",
                                (key,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["qor"] = json.loads(d["qor"])
        d["inputs"] = json.loads(d["inputs"])
        return d

    def add_evaluation(self, variant_id: int, inputs: Dict[str, Any],
                       qor: Dict[str, Any], runtime_s: Optional[float] = None,
                       replace: bool = False, check: bool = True) -> str:
        """Store one evaluation under eval_key(inputs); returns the key.
        Failed runs (status != ok) are stored too. Raises ValueError when
        the qor.json run record disagrees with the inputs, or when the key
        is already stored and replace is False."""
        key = eval_key(inputs)
        diffs = check_record(qor, inputs) if check else []
        if diffs:
            raise ValueError("qor.json does not match evaluation inputs: "
                             + "; ".join(diffs))
        vals = {
            "key": key, "variant_id": variant_id,
            "fidelity": inputs["fidelity"], "platform": inputs["platform"],
            "seed": inputs["seed"], "status": qor.get("status", "unknown"),
            "failed_stage": qor.get("failed_stage"),
            "runtime_s": runtime_s,
            "inputs": canonical_json(inputs), "qor": canonical_json(qor),
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
        for m in METRIC_COLUMNS:
            vals[m] = qor.get(m)
        cols = ", ".join(vals)
        qs = ", ".join("?" for _ in vals)
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        try:
            self.conn.execute("%s INTO evaluation(%s) VALUES (%s)" % (verb, cols, qs),
                              tuple(vals.values()))
        except sqlite3.IntegrityError as e:
            raise ValueError("evaluation %s already stored" % key[:12]) from e
        self.conn.commit()
        return key

    def evaluations(self, design: Optional[str] = None) -> List[Dict[str, Any]]:
        q = ("SELECT d.name AS design, v.choices, v.capability, e.* FROM evaluation e "
             "JOIN variant v ON v.id = e.variant_id "
             "JOIN design d ON d.id = v.design_id")
        args: tuple = ()
        if design:
            q += " WHERE d.name = ?"
            args = (design,)
        q += " ORDER BY d.name, e.fidelity, e.platform, e.created"
        return [dict(r) for r in self.conn.execute(q, args)]

    def import_qor(self, qor_path: str, rtl: Iterable[str], seed: int = 0,
                   choices: Optional[Dict[str, Any]] = None,
                   runtime_s: Optional[float] = None) -> str:
        """Import one qor.json file. Its key inputs come from its run
        record (inputs_from_qor) and the hash of the given RTL. Importing
        the same result twice is a no-op; returns the key."""
        with open(qor_path) as f:
            qor = json.load(f)
        rtl_sha = sha256_rtl(rtl)
        inputs = inputs_from_qor(qor, rtl_sha, seed)
        key = eval_key(inputs)
        if self.lookup(key) is not None:
            return key
        did = self.design(qor.get("design") or "unknown")
        vid = self.variant(did, rtl_sha, choices)
        return self.add_evaluation(vid, inputs, qor, runtime_s)


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m zuspec.synth.explore.db")
    ap.add_argument("--db", required=True, help="SQLite database file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="import qor.json files")
    imp.add_argument("qor", nargs="+")
    imp.add_argument("--rtl", nargs="+", required=True,
                     help="RTL files or directories the results are for")
    imp.add_argument("--seed", type=int, default=0)
    ls = sub.add_parser("list", help="list evaluations")
    ls.add_argument("--design")
    a = ap.parse_args(argv)
    with ExploreDB(a.db) as db:
        if a.cmd == "import":
            for q in a.qor:
                print("%s %s" % (db.import_qor(q, a.rtl, a.seed)[:16], q))
        else:
            for e in db.evaluations(a.design):
                print("%-10s %-3s %-9s %-6s area=%-9s wns=%-9s depth=%-4s %s"
                      % (e["design"], e["fidelity"], e["platform"], e["status"],
                         e["cell_area_um2"], e["wns_ps"], e["logic_depth"],
                         e["key"][:12]))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
