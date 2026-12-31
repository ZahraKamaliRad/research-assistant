import sqlite3
from contextlib import closing
from pathlib import Path

class SQLiteAdapter:
    def __init__(self, path="research.sqlite"):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def get_case(self, user_id, case_id):
        with closing(self.connect()) as connection:
            row = connection.execute("""
                SELECT c.case_id, c.owner_id, c.topic, c.summary
                FROM cases AS c JOIN users AS u ON u.user_id = ?
                WHERE c.case_id = ? AND (c.owner_id = u.user_id OR u.role = 'admin')
            """, (user_id, case_id)).fetchone()
            return dict(row) if row is not None else None

def history_tool(db_adapter, state):
    with closing(db_adapter.connect()) as db:
        rows = db.execute("""
            SELECT c.case_id, c.summary, m.message_id, m.content
            FROM cases c JOIN users u ON u.user_id = ?
            LEFT JOIN sessions s ON s.case_id = c.case_id AND s.owner_id = c.owner_id
            LEFT JOIN messages m ON m.session_id = s.session_id
            WHERE c.case_id = ? AND (c.owner_id = u.user_id OR u.role = 'admin')
            ORDER BY m.message_id
        """, (state["user"], state["case"])).fetchall()
    return [dict(row) for row in rows]
