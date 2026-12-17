"""Benchmark, unit, and isolation test suite for Stage 2C and validate_stage2.py.

All expected benchmark counts live strictly here (never hardcoded in runtime code):
  - Step 1 / 1a: 485,453 samples, 5,750 journeys, 58,299 dests, 158,306 obs, 6,894 R journeys,
                 485,702 B01, 249 rejected, 637 stale destinations, 5,768 PT (4,645/1,008/97/18), 11,351 unk paths
  - Step 3: all 7 microsecond boundary synthetic tests at B1/B2 ± 1u
  - Step 4: exact split table (train 235,402 / val 114,233 / test 126,490 / bq 9,328) + excluding quarantine totals
  - Step 6: standalone validate_stage2.py does NOT import stage2c_temporal_split, all 6 pairwise overlaps == 0,
            all 5 negative mutation tests caught
  - Step 7a: lead seconds (<1s: 1, <60s: 51, <300s: 1,173, <900s: 15,605), min lead 0.887154s on 14738 SPZ->ISM,
             13009 + 13010 == 76,673
"""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "v2"))

import stage2c_temporal_split as s2c  # noqa: E402
import validate_stage2 as v2  # noqa: E402


class TestStage2CIsolationAndBoundaryUnitTests(unittest.TestCase):
    def test_validator_does_not_import_splitter(self) -> None:
        src = (REPO_ROOT / "scripts" / "v2" / "validate_stage2.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        for mod in imported:
            self.assertNotIn("stage2c_temporal_split", mod)

    def test_seven_microsecond_boundary_cases(self) -> None:
        results = s2c.run_synthetic_boundary_unit_tests()
        self.assertEqual(len(results), 7)
        self.assertTrue(all(r["passed"] for r in results))

    def test_crlf_vs_lf_in_memory_diagnostic(self) -> None:
        """Verify mismatch raises ValueError and exposes CRLF/LF diagnosis without modifying disk."""
        tmp_dir = REPO_ROOT / "data" / "v2" / "stage2" / "_tmp_crlf_test"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            f = tmp_dir / "sample.py"
            lf_bytes = b"print('a')\nprint('b')\n"
            crlf_bytes = b"print('a')\r\nprint('b')\r\n"
            f.write_bytes(crlf_bytes)
            sums = tmp_dir / "SHA256SUMS.tmp"
            sums.write_text(f"{v2.sha256_bytes(lf_bytes)}  sample.py\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                v2.verify_checksum_manifest_with_crlf_diag(sums, tmp_dir)
            self.assertIn("crlf_vs_lf_explains_mismatch", str(ctx.exception))
            self.assertIn("true", str(ctx.exception).lower())
            # Disk bytes must remain untouched
            self.assertEqual(f.read_bytes(), crlf_bytes)
        finally:
            for child in tmp_dir.glob("*"):
                child.unlink()
            tmp_dir.rmdir()


class TestStage2CPublishedBenchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits_dir = s2c.STAGE2C_SPLITS_DIR
        cls.meta_dir = s2c.STAGE2_META_DIR
        cls.jm = pd.read_parquet(cls.splits_dir / "journey_split_manifest.parquet")
        cls.sm = pd.read_parquet(cls.splits_dir / "sample_split_manifest.parquet")
        cls.tr = pd.read_parquet(cls.splits_dir / "train_sample_ids.parquet")
        cls.va = pd.read_parquet(cls.splits_dir / "validation_sample_ids.parquet")
        cls.te = pd.read_parquet(cls.splits_dir / "test_sample_ids.parquet")
        cls.bq = pd.read_parquet(cls.splits_dir / "boundary_quarantine.parquet")
        cls.summary = json.loads((cls.meta_dir / "stage2c_summary.json").read_text(encoding="utf-8"))
        cls.val_res = json.loads((cls.meta_dir / "stage2_validation_results.json").read_text(encoding="utf-8"))

    def test_step1a_upstream_counts(self) -> None:
        s1a = self.summary["step1a_key_conversion"]
        self.assertEqual(s1a["key_map_rows"], 158306)
        self.assertEqual(s1a["canonical_journeys"], 6894)
        self.assertEqual(s1a["re_enumerated_candidate_pairs"], 485702)
        self.assertEqual(s1a["re_enumerated_rejected_pairs"], 249)
        self.assertEqual(s1a["re_enumerated_accepted_pairs"], 485453)
        self.assertEqual(s1a["stale_triggers_in_samples"], 0)
        self.assertEqual(s1a["samples_with_stale_destination"], 637)
        self.assertEqual(s1a["pass_through_candidates"], 5768)
        ptc = s1a["pass_through_classifications"]
        self.assertEqual(ptc.get("inferred_pass_through"), 4645)
        self.assertEqual(ptc.get("missing_timetable_evidence"), 1008)
        self.assertEqual(ptc.get("unmatched_wtt_code"), 97)
        self.assertEqual(ptc.get("present_in_ptt"), 18)
        self.assertEqual(s1a["unknown_zone_paths"], 11351)

    def test_step4_exact_split_table_and_non_quarantine_totals(self) -> None:
        expected = {
            "train": {"samples": 235402, "destination_events": 28371, "journeys": 2814, "overdue_schedules": 30708, "train_12004_samples": 29},
            "validation": {"samples": 114233, "destination_events": 13894, "journeys": 1375, "overdue_schedules": 14595, "train_12004_samples": 15},
            "test": {"samples": 126490, "destination_events": 15174, "journeys": 1504, "overdue_schedules": 13878, "train_12004_samples": 16},
            "boundary_quarantine": {"samples": 9328, "destination_events": 860, "journeys": 57, "overdue_schedules": 1354, "train_12004_samples": 0},
        }
        per_split = self.summary["coverage_report"]["per_split"]
        for sp, exp in expected.items():
            for k, v in exp.items():
                self.assertEqual(per_split[sp][k], v, f"{sp}.{k}: expected {v}, got {per_split[sp][k]}")
            # Bucket sum matches split total
            self.assertEqual(sum(per_split[sp]["scheduled_remaining_buckets"].values()), exp["samples"])

        # Individual manifest file row counts
        self.assertEqual(len(self.jm), 5750)
        self.assertEqual(len(self.sm), 485453)
        self.assertEqual(len(self.tr), 235402)
        self.assertEqual(len(self.va), 114233)
        self.assertEqual(len(self.te), 126490)
        self.assertEqual(len(self.bq), 9328)

        # Excluding boundary_quarantine
        nq = self.summary["coverage_report"]["excluding_boundary_quarantine"]
        self.assertEqual(nq["samples"], 476125)
        self.assertEqual(nq["triggers"], 57387)
        self.assertEqual(nq["destination_events"], 57439)
        self.assertEqual(nq["journeys"], 5693)
        self.assertEqual(nq["trains"], 137)
        self.assertEqual(nq["destination_stations"], 282)
        self.assertEqual(nq["overdue_schedules"], 59181)
        self.assertEqual(nq["train_12004_gzb_to_on_samples"], 60)

    def test_step6_all_pairwise_overlaps_zero_and_five_negative_tests(self) -> None:
        self.assertTrue(self.val_res["all_checks_passed"])
        ov = self.val_res["split_boundary_and_overlap_validation"]["pairwise_overlaps"]
        self.assertEqual(len(ov), 6)
        for pair_key, d in ov.items():
            for ent, cnt in d.items():
                self.assertEqual(cnt, 0, f"Overlap {pair_key}.{ent} = {cnt}")
        neg = self.val_res["in_memory_negative_mutation_tests"]
        self.assertEqual(len(neg), 5)
        self.assertTrue(all(x["passed"] for x in neg))
        self.assertEqual(
            self.val_res["upstream_key_and_stale_validation"]["independent_suffix_min_stale_violations"],
            0,
        )

    def test_step7a_retrospective_benchmarks(self) -> None:
        r7a = self.summary["retrospective_diagnostics_7a"]
        ls = r7a["lead_seconds_all_before_quarantine"]
        self.assertEqual(ls["lt_1s"], 1)
        self.assertEqual(ls["lt_60s_precision_sensitive"], 51)
        self.assertEqual(ls["lt_300s"], 1173)
        self.assertEqual(ls["lt_900s"], 15605)

        ml = r7a["minimum_recorded_lead"]
        self.assertAlmostEqual(ml["lead_seconds"], 0.887154, places=6)
        self.assertEqual(ml["train_no"], "14738")
        self.assertEqual(ml["journey_date"], "2026-01-04")
        self.assertEqual(ml["current_station_code"], "SPZ")
        self.assertEqual(ml["destination_station_code"], "ISM")

        conc = r7a["concentration_before_quarantine"]
        self.assertEqual(conc["trains_13009_plus_13010_samples"], 76673)


if __name__ == "__main__":
    unittest.main()
