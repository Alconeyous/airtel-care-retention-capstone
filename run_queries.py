import csv
import re
import sqlite3
from pathlib import Path


DATABASE_PATH = Path("data/care.db")
QUERIES_PATH = Path("queries.sql")
OUTPUT_DIR = Path("outputs")


def parse_named_queries(sql_text):
    matches = list(
        re.finditer(
            r"^--\s*name:\s*(\S+)\s*$",
            sql_text,
            flags=re.MULTILINE,
        )
    )
    queries = {}
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(sql_text)
        queries[match.group(1)] = sql_text[start:end].strip().rstrip(";")
    return queries


def write_query_results(connection, sql_text, output_dir=OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = parse_named_queries(sql_text)
    for name, query in queries.items():
        cursor = connection.execute(query)
        columns = [description[0] for description in cursor.description]
        rows = cursor.fetchall()
        output_path = output_dir / f"{name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.writer(output_file)
            writer.writerow(columns)
            writer.writerows(rows)
    return queries


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sql_text = QUERIES_PATH.read_text(encoding="utf-8")
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        queries = write_query_results(connection, sql_text)
        if "q09_features" in queries:
            cursor = connection.execute(
                parse_named_queries(sql_text)["q09_features"]
            )
            with open(
                "outputs/subscriber_features.csv",
                "w",
                newline="",
                encoding="utf-8",
            ) as output_file:
                writer = csv.writer(output_file)
                writer.writerow(
                    [description[0] for description in cursor.description]
                )
                writer.writerows(cursor.fetchall())
    finally:
        connection.close()


if __name__ == "__main__":
    main()
