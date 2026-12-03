"""Unit & integration tests for Phase 2C Ariyadasa expansion, bias diagnostics & v2 splits."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from combined_ml.adapters.ariyadasa_adapter import (  # noqa: E402
    build_ariyadasa_manifest,
    map_ariyadasa_label,
    parse_ariyadasa_timestamp,
)
from combined_ml.adapters.compphish_adapter import build_compphish_manifest  # noqa: E402
from combined_ml.extraction.offline_extractor import (  # noqa: E402
    COMBINED_CORE_FEATURES,
    run_offline_feature_extraction,
)
from combined_ml.splitting.evaluation_splits_v2 import build_v2_evaluation_splits  # noqa: E402
from combined_ml.validation.bias_and_quality_v2 import generate_v2_quality_and_bias_report  # noqa: E402
from combined_ml.validation.combine_and_dedup import combine_and_deduplicate_v2  # noqa: E402


class TestPhase2CExpansion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="phishguard_phase2c_")
        self.comp_dir = os.path.join(self.tmp, "raw", "compphish")
        self.ari_dir = os.path.join(self.tmp, "raw", "ariyadasa_2021")
        self.manifest_dir = os.path.join(self.tmp, "manifests")
        self.quarantine_dir = os.path.join(self.tmp, "quarantine")
        self.processed_dir = os.path.join(self.tmp, "processed")
        self.reports_dir = os.path.join(self.tmp, "reports")
        for d in (
            os.path.join(self.comp_dir, "All_HTML"),
            self.ari_dir,
            self.manifest_dir,
            self.quarantine_dir,
            self.processed_dir,
            self.reports_dir,
        ):
            os.makedirs(d, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ariyadasa_label_and_timestamp_parsing(self):
        self.assertEqual(map_ariyadasa_label(1), 0)  # Phishing
        self.assertEqual(map_ariyadasa_label(0), 1)  # Legitimate
        with self.assertRaises(ValueError):
            map_ariyadasa_label(9)

        self.assertEqual(parse_ariyadasa_timestamp("2021-10-31 16:35:38"), "2021-10-31T16:35:38Z")
        self.assertIsNone(parse_ariyadasa_timestamp("0000-00-00 00:00:00"))
        self.assertIsNone(parse_ariyadasa_timestamp(None))

    def test_cross_source_combine_conflict_bias_and_splits(self):
        # 1. Build small CompPhish source
        comp_rows = [
            # Shared URL across sources WITH CONFLICTING LABEL -> must quarantine both
            {"serial_number": 1, "url": "https://shared-conflict.example/auth", "label": 0},  # CompPhish legit (1)
            # Duplicate canonical URL same label across sources -> dedup
            {"serial_number": 2, "url": "https://shared-dup.example/page", "label": 1},  # CompPhish phish (0)
        ]
        with open(os.path.join(self.comp_dir, "All_HTML", "1.txt"), "w", encoding="utf-8") as fh:
            fh.write("<html><head><title>Portal A</title></head><body><a href='/home'>Home</a></body></html>")
        with open(os.path.join(self.comp_dir, "All_HTML", "2.txt"), "w", encoding="utf-8") as fh:
            fh.write("<html><head><title>Login</title></head><body><form action='https://x.evil/p'><input type='password'></form></body></html>")

        for i in range(10, 18):
            is_phish = 1 if i % 2 == 0 else 0
            u = f"https://cmp-dom-{i}.example/" if is_phish == 0 else f"https://cmp-dom-{i}.example/verify/login"
            comp_rows.append({"serial_number": i, "url": u, "label": is_phish})
            with open(os.path.join(self.comp_dir, "All_HTML", f"{i}.txt"), "w", encoding="utf-8") as fh:
                fh.write(f"<html><head><title>Cmp {i}</title></head><body><p>Sample {i}</p></body></html>")

        pd.DataFrame(comp_rows).to_excel(os.path.join(self.comp_dir, "Mapping_File.xlsx"), index=False)

        # 2. Build Ariyadasa source with index.sql + dataset_part_1.zip
        sql_lines = [
            "INSERT INTO `index` (`rec_id`, `url`, `website`, `result`, `created_date`) VALUES",
            "(1, 'https://shared-conflict.example/auth', 'ari_1.html', 1, '2021-03-01 10:00:00'),",  # conflicts with CompPhish 0
            "(2, 'https://shared-dup.example/page', 'ari_2.html', 1, '2021-03-02 10:00:00'),",       # same phishing label
        ]
        zip_path = os.path.join(self.ari_dir, "dataset_part_1.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("ari_1.html", "<html><head><title>Conflict Phish</title></head><body><p>C1</p></body></html>")
            zf.writestr("ari_2.html", "<html><head><title>Dup Phish</title></head><body><form><input type='password'></form></body></html>")

            for j in range(10, 26):
                res = 1 if j % 2 == 0 else 0
                dt = f"2021-0{1 + (j % 9)}-15 12:00:00"
                # Include query/comma edge case in one URL
                url = f"https://ari-dom-{j}.example/articles/guide_{j}.html?a=1,2" if res == 0 else f"https://ari-dom-{j}.example/update/signin"
                fn = f"ari_{j}.html"
                sep = ";" if j == 25 else ","
                sql_lines.append(f"({j}, '{url}', '{fn}', {res}, '{dt}'){sep}")
                if j != 25:  # leave j==25 missing HTML on purpose to verify NaN missingness handling
                    zf.writestr(fn, f"<html><head><title>Ari {j}</title></head><body><p>Body {j}</p><a href='/x'>x</a></body></html>")

        with open(os.path.join(self.ari_dir, "index.sql"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(sql_lines) + "\n")

        cmp_res = build_compphish_manifest(self.comp_dir, self.manifest_dir)
        ari_res = build_ariyadasa_manifest(self.ari_dir, self.manifest_dir)
        self.assertEqual(ari_res["total_discovered"], 18)
        self.assertEqual(ari_res["paired_html_count"], 17)
        self.assertEqual(ari_res["valid_timestamp_count"], 18)

        dedup_res = combine_and_deduplicate_v2(
            cmp_res["manifest_df"],
            ari_res["manifest_df"],
            self.manifest_dir,
            self.quarantine_dir,
            max_per_domain=25,
        )
        rb = dedup_res["stats"]["removal_breakdown_by_reason_and_source"]
        self.assertEqual(rb["conflicting_url_label"]["total"], 2)
        self.assertEqual(rb["duplicate_canonical_url"]["total"], 1)

        ext_res = run_offline_feature_extraction(
            dedup_res["clean_df"],
            processed_dir=self.processed_dir,
            progress_every=0,
            output_basename="combined_features_v2",
        )
        comb_df = ext_res["combined_df"]
        self.assertEqual(ext_res["feature_count"], 55)
        self.assertEqual(len(COMBINED_CORE_FEATURES), 55)

        missing_row = comb_df.loc[comb_df["registrable_domain"] == "ari-dom-25.example"].iloc[0]
        self.assertEqual(int(missing_row["html_available"]), 0)
        self.assertTrue(np.isnan(missing_row["total_forms"]))

        q_res = generate_v2_quality_and_bias_report(
            compphish_adapter_stats={k: v for k, v in cmp_res.items() if k != "manifest_df"},
            ariyadasa_adapter_stats={k: v for k, v in ari_res.items() if k != "manifest_df"},
            dedup_v2_stats=dedup_res["stats"],
            extract_v2_stats={k: v for k, v in ext_res.items() if k != "combined_df"},
            combined_v2_df=comb_df,
            v1_df=None,
            reports_dir=self.reports_dir,
        )
        self.assertIn("compphish_v4", q_res["report"]["class_distribution_by_source"])
        self.assertIn("ariyadasa_2021", q_res["report"]["class_distribution_by_source"])
        self.assertIn("total_forms", q_res["report"]["missing_value_percentage_by_feature"])

        sp1 = build_v2_evaluation_splits(comb_df, self.processed_dir, self.reports_dir, random_state=42)
        sp2 = build_v2_evaluation_splits(comb_df, self.processed_dir, self.reports_dir, random_state=42)
        self.assertEqual(
            sp1["stats"]["combined_domain_grouped"]["splits"],
            sp2["stats"]["combined_domain_grouped"]["splits"],
        )
        self.assertTrue(sp1["stats"]["combined_domain_grouped"]["domain_disjoint_verified"])
        self.assertTrue(sp1["stats"]["cross_source_domain_disjoint"]["ariyadasa_to_compphish"]["domain_disjoint_verified"])
        self.assertFalse(sp1["stats"]["temporal_evaluation_audit"]["combined_true_temporal_possible"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
