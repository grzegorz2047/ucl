from io import BytesIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import submit_order as so


def record(i):
    return f"{i:016x}"


def key(i):
    return so.record_key(record(i))


def wait(i, ms, idx=1):
    return (f"[  456.234][123][INFO ] D3D12.X: slow pipeline wait {ms} ms "
            f"(count=7 total=8960 ms max=8234 ms) kind=compute wait_id={idx} "
            f"outcome=built record={record(i)} key={key(i)} phase=gameplay at_submit=true\n")


def pair(i):
    return [f"use\t{key(i)}\tcompute\tcold\t-", f"build\tcompute\t12\t{record(i)}\tcold\t75\t333"]


def manifest(rows):
    return "# ucl pso manifest v1: seq\n" + "".join(f"{n}\t10\t{row}\n" for n, row in enumerate(rows))


def audit(log, rows):
    return so.analyze(BytesIO(log.encode()), BytesIO(manifest(rows).encode()))


P = "present\t1024"


class Order(unittest.TestCase):
    def test_individual_not_bucket_or_slot(self):
        r = audit(wait(1, 200) + wait(1, 90, 2) + wait(2, 220, 3), [P, *pair(1), *pair(2)])
        self.assertEqual(r["order"], key(2) + "," + key(1))
        self.assertEqual(r["selected_event_ms"], 510)
        self.assertEqual(r["selected"][1]["peak_ms"], 200)
        self.assertEqual(r["selected"][1]["builds"]["slot_ms"], 333)

    def test_exclude(self):
        for old, new in (("gameplay", "loading"), ("true", "false"), ("built", "broken"),
                         ("compute", "graphics"), ("INFO", "WARN"), ("\n", "")):
            self.assertFalse(audit(wait(1, 600).replace(old, new), [P, *pair(1)])["order"])

    def test_require_build_and_use_after_last_present(self):
        for rows in ([P, *pair(1), "present\t2048"], [P, pair(1)[0]], [P, pair(1)[1]],
                     [P, *pair(2)], [P, pair(1)[0].replace("compute","graphics"), pair(1)[1]]):
            self.assertFalse(audit(wait(1, 600), rows)["order"])

    def test_invalid_key_or_id(self):
        w = wait(1, 500)
        for log in (w + w, w.replace(key(1),key(2)), w.replace("id=1","id=-1"), wait(0, 100)):
            with self.assertRaises(ValueError):
                audit(log, [P, *pair(1)])

    def test_wrong_format(self):
        for raw in ("", "bogus", manifest([P]).replace("0\t10", "1\t10"),
                    manifest(["invalid", P]), manifest(pair(1))):
            with self.assertRaises(ValueError):
                so.analyze(BytesIO(), BytesIO(raw.encode()))

    def test_limit_and_tie(self):
        rows = [P] + [e for i in range(10, 0, -1) for e in pair(i)]
        r = audit("".join(wait(i, 100, i) for i in range(1, 11)), rows)
        self.assertEqual(r["matching_keys"], 10)
        self.assertEqual(r["order"], ",".join(key(i) for i in range(10, 2, -1)))

    def test_recipe_limit_and_tail_reset(self):
        rows = [P] + [f"use\t{record(i)}\tgraphics\tready\t{record(i)}" for i in range(4096)]
        with self.assertRaises(ValueError):
            audit("", rows + pair(1))
        self.assertEqual(audit(wait(1, 501), rows + pair(1) + [P] + pair(1))["order"], key(1))

    def test_legacy_and_multiple_calls(self):
        use, build = pair(1)
        r = audit(wait(1, 100), [P, use[:-2], use, build, build + "\t-\tdisk\t-\treused"])
        g = r["selected"][0]
        self.assertEqual(r["tail_compute"], 1)
        self.assertEqual(g["builds"]["sources"], {"cold":1, "disk":1})
        self.assertEqual(g["builds"]["driver_ms"], 150)


if __name__ == "__main__":
    unittest.main()
