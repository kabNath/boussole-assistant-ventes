"""Exercise the real request pipeline and SQLite with controlled tool calls."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import chatbot_core as cc
import pipeline
import rag
import verify


def reply(text="", **calls):
    return Obj(message=Obj(content=text, tool_calls=[
        Obj(function=Obj(name=k, arguments=v)) for k, v in calls.items()]))


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, tools, **kw):
        self.calls.append(([t["function"]["name"] for t in tools], messages[1]["content"]))
        return next(self.responses)


class Scope(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = str(Path(tmp.name) / "demo.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE sales(region TEXT, sales REAL, segment TEXT, sales_rep TEXT, discount REAL)")
        con.executemany("INSERT INTO sales VALUES(?,?,?,?,?)", [
            ("North", 120.25, "New", "Rep1", .18), ("North", 380.50, "Returning", "AP12", .04),
            ("East", 115.55, "New", "AP8", .17), ("East", 250, "Returning", "Rep2", .09)])
        con.commit()
        con.close()
        self.addCleanup(cc.reset_db, cc.use_db(db))
        for module, attr, value in [
                (cc, "build_system_prompt", "Test"), (rag, "index_exists", True),
                (rag, "search", [{"source": "rules.md", "heading": "Policy",
                                  "text": "New customers may receive 10% without approval.\nReturning customers may receive 20%.", "score": .8}])]:
            stub = patch.object(module, attr, return_value=value)
            stub.start()
            self.addCleanup(stub.stop)
        self.doc = "give the maximum discount for a new customer without approval according to the discount policy. Cite the source filename."
        self.num = "What are the total sales for North across all dates, rounded to cents?"
        self.question = self.num + " Also " + self.doc
        self.bad = "SELECT SUM(sales), MAX(discount) FROM sales WHERE region='North' AND segment='New' AND sales_rep NOT LIKE 'AP%'"
        self.good = "SELECT ROUND(SUM(sales),2) FROM sales WHERE region='North'"
        self.search = reply(search_docs={"query": "discount policy"})
        self.policy = reply("10% (rules.md)")

    def ask(self, q, client):
        self.events = []
        result = pipeline.respond(q, client=client, on_event=self.events.append, no_cache=True, persist=False)
        self.assertIsNone(result["error"])
        return result

    def test_old_verifier_accepts_wrong_scope(self):
        rows, _ = cc.run_query(self.bad)
        self.assertTrue(verify.check("Sales of 120.25", [(self.bad, rows)])["ok"])
        self.assertEqual(cc._regional_total(self.num), 500.75)

    def test_read_connections_closed(self):
        opened = []
        connect = sqlite3.connect

        def track(*args, **kwargs):
            con = connect(*args, **kwargs)
            opened.append(con)
            self.addCleanup(con.close)
            return con

        with patch.object(cc.sqlite3, "connect", side_effect=track):
            cc.run_query(self.good)
            self.assertEqual(cc._regional_total(self.num), 500.75)
            with self.assertRaises(sqlite3.OperationalError):
                with cc._connect() as con:
                    con.execute("SELECT * FROM nonexistent_table")

        self.assertEqual(len(opened), 3)
        for con in opened:
            with self.assertRaises(sqlite3.ProgrammingError):
                con.execute("SELECT 1")

    def test_scope_and_retry(self):
        for wrong in [self.bad, self.good + " AND segment='New'", self.good + " AND sales_rep NOT LIKE 'AP%'",
                      self.good.replace("North", "East")]:
            client = Client(reply(run_sql={"sql": wrong}), reply(run_sql={"sql": self.good}),
                            reply("North 500.75"), self.search, self.policy)
            result = self.ask(self.question, client)
            self.assertTrue(result["verified"])
            self.assertEqual(result["intent"], "mixed")
            self.assertEqual([s for s, _ in result["queries"]], [self.good])
            self.assertTrue(any(e["type"] == "sql_error" for e in self.events))
            self.assertEqual(client.calls, [(["run_sql"], self.num)]*3 + [(["search_docs"], self.doc)]*2)

    def test_other_region_reverse_order(self):
        q = "What is the discount policy? Separately, what are the total sales in East?"
        client = Client(self.search, self.policy, reply(run_sql={"sql": self.good.replace("North", "East")}),
                        reply("East 365.55"))
        self.assertTrue(self.ask(q, client)["verified"])

    def test_explicit_filter_is_retained(self):
        q = "Total sales in North for new customers? Also " + self.doc
        client = Client(reply(run_sql={"sql": self.good + " AND segment='New'"}),
                        reply("120.25"), self.search, self.policy)
        self.assertTrue(self.ask(q, client)["verified"])

    def test_no_cross_evidence(self):
        for invalid in ["18% (rules.md)", "20% (rules.md)", "10%", "Unknown (rules.md)"]:
            client = Client(reply(run_sql={"sql": self.good}), reply("North 500.75"), self.search, reply(invalid))
            self.assertFalse(self.ask(self.question, client)["verified"])

    def test_missing_index(self):
        with patch.object(rag, "index_exists", return_value=False):
            self.assertFalse(self.ask(self.question, Client())["verified"])

    def test_no_split(self):
        for q in [self.num, self.doc, "Total sales above the discount policy limit?",
                  "Total sales in East? Also apply the policy to that amount."]:
            self.assertIsNone(pipeline.independent_parts(q))


if __name__ == "__main__":
    unittest.main()
