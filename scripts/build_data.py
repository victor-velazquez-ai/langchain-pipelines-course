"""Construye la base SQLite ficticia a partir de los JSON versionados."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "meridian"
DATABASE = DATA / "meridian.db"


def main() -> None:
    shipments = json.loads((DATA / "shipments.json").read_text(encoding="utf-8"))
    invoices = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((DATA / "invoices").glob("*.json"))
    ]
    if DATABASE.exists():
        DATABASE.unlink()
    with sqlite3.connect(DATABASE) as connection:
        connection.executescript(
            """
            CREATE TABLE shipments (
              shipment_id TEXT PRIMARY KEY,
              customer TEXT NOT NULL,
              status TEXT NOT NULL,
              delay_hours INTEGER NOT NULL,
              service_level TEXT NOT NULL,
              eta TEXT NOT NULL
            );
            CREATE TABLE invoices (
              invoice_id TEXT PRIMARY KEY,
              shipment_id TEXT NOT NULL,
              customer TEXT NOT NULL,
              total REAL,
              status TEXT NOT NULL,
              issued_on TEXT NOT NULL
            );
            """
        )
        connection.executemany(
            "INSERT INTO shipments VALUES (:shipment_id, :customer, :status, :delay_hours, :service_level, :eta)",
            shipments,
        )
        connection.executemany(
            "INSERT INTO invoices VALUES (:invoice_id, :shipment_id, :customer, :total, :status, :issued_on)",
            invoices,
        )
    print(f"Base creada: {DATABASE} ({DATABASE.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
