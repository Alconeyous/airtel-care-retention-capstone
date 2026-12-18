import csv
import os
import sqlite3


DATABASE_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def connect_database(database_path=DATABASE_PATH):
    os.makedirs(os.path.dirname(database_path), exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def load_csv_rows(path):
    with open(path, "r", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def build_database(database_path=DATABASE_PATH):
    if os.path.exists(database_path):
        os.remove(database_path)

    connection = connect_database(database_path)
    try:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as schema_file:
            connection.executescript(schema_file.read())

        with connection:
            plans = load_csv_rows("data/plans.csv")
            connection.executemany(
                """
                INSERT INTO plans
                    (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["plan_id"],
                        row["plan_name"],
                        row["line"],
                        float(row["monthly_price_inr"]),
                        float(row["data_cap_gb"]),
                    )
                    for row in plans
                ],
            )

            agents = load_csv_rows("data/agents.csv")
            connection.executemany(
                """
                INSERT INTO agents
                    (agent_id, agent_name, city, hours_before, hours_after)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["agent_id"],
                        row["agent_name"],
                        row["city"],
                        float(row["hours_before"]),
                        float(row["hours_after"]),
                    )
                    for row in agents
                ],
            )

            subscribers = load_csv_rows("data/clean/subscribers.csv")
            connection.executemany(
                """
                INSERT INTO subscribers (
                    subscriber_id, name, phone, city, plan_id, contract,
                    tenure_months, monthly_charges_inr, support_calls_30d,
                    autopay, signup_date, cancellation_reason,
                    retention_offer_declined, churned, country
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'India')
                """,
                [
                    (
                        row["subscriber_id"],
                        row["name"],
                        row["phone"],
                        row["city"],
                        row["plan_id"],
                        row["contract"],
                        int(row["tenure_months"]),
                        float(row["monthly_charges_inr"]),
                        int(row["support_calls_30d"]),
                        1 if row["autopay"] == "Yes" else 0,
                        row["signup_date"] or None,
                        row["cancellation_reason"] or None,
                        int(row["retention_offer_declined"]),
                        int(row["churned"]),
                    )
                    for row in subscribers
                ],
            )

            tickets = load_csv_rows("data/clean/tickets.csv")
            connection.executemany(
                """
                INSERT INTO tickets (
                    ticket_id, subscriber_id, created_at, category, channel,
                    priority, city, agent_id, resolution_hours, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["ticket_id"],
                        row["subscriber_id"],
                        row["created_at"],
                        row["category"],
                        row["channel"],
                        row["priority"],
                        row["city"],
                        row["agent_id"],
                        float(row["resolution_hours"]) if row["resolution_hours"] else None,
                        row["text"],
                    )
                    for row in tickets
                ],
            )

            usage_rows = load_csv_rows("data/clean/monthly_usage.csv")
            connection.executemany(
                """
                INSERT INTO monthly_usage (subscriber_id, month, data_gb)
                VALUES (?, ?, ?)
                """,
                [
                    (
                        row["subscriber_id"],
                        row["month"],
                        float(row["data_gb"]),
                    )
                    for row in usage_rows
                ],
            )
        run_constraint_tests(connection)
        write_db_counts(connection)
        return connection
    except Exception:
        connection.close()
        raise


def _test_insert(connection, test_name, sql, parameters):
    savepoint = "constraint_test"
    connection.execute("SAVEPOINT " + savepoint)
    try:
        connection.execute(sql, parameters)
    except sqlite3.IntegrityError:
        result = "passed"
    else:
        result = "failed"
        connection.rollback()
    finally:
        connection.execute("ROLLBACK TO " + savepoint)
        connection.execute("RELEASE " + savepoint)
    return (test_name, result)


def run_constraint_tests(connection):
    tests = []
    tests.append(
        _test_insert(
            connection,
            "unknown_plan",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_UNKNOWN_PLAN", "Test Name", "9999999999", "Delhi",
             "P999", "month-to-month", 12, 499.0, 0, 1, 0, 0),
        )
    )
    tests.append(
        _test_insert(
            connection,
            "duplicate_subscriber",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S0001", "Test Name", "9999999998", "Delhi",
             "P01", "month-to-month", 12, 499.0, 0, 1, 0, 0),
        )
    )
    tests.append(
        _test_insert(
            connection,
            "duplicate_phone",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "TEST_DUP_PHONE",
                "Test Name",
                connection.execute(
                    "SELECT phone FROM subscribers LIMIT 1"
                ).fetchone()[0],
                "Delhi",
                "P01",
                "month-to-month",
                12,
                499.0,
                0,
                1,
                0,
                0,
            ),
        )
    )
    tests.append(
        _test_insert(
            connection,
            "null_name",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_NULL_NAME", None, "9999999997", "Delhi",
             "P01", "month-to-month", 12, 499.0, 0, 1, 0, 0),
        )
    )
    tests.append(
        _test_insert(
            connection,
            "unknown_subscriber_ticket",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_ORPHAN_TICKET", "S999999", "2026-10-31T12:00:00",
             "other", "app", "Low", "Delhi", "A01", 10.0, "Test"),
        )
    )

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["test", "result"])
        writer.writerows(tests)
    return dict(tests)


def write_db_counts(connection):
    table_names = ("plans", "agents", "subscribers", "tickets", "monthly_usage")
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["table", "count"])
        for table_name in table_names:
            count = connection.execute(
                "SELECT COUNT(*) FROM " + table_name
            ).fetchone()[0]
            writer.writerow([table_name, count])


if __name__ == "__main__":
    database = build_database()
    database.close()
