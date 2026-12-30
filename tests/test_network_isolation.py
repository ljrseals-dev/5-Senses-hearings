import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from senses_hearing.acceptance import run
from senses_hearing.models.minicpm_o.adapter import _evaluate_network_isolation

ROOT = Path(__file__).resolve().parents[1]
ROUTE_HEADER = "Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT\n"
BLOCKED_PROBES = [
    {"target": "1.1.1.1:443", "blocked": True},
    {"target": "8.8.8.8:53", "blocked": True},
    {"target": "huggingface.co:443/dns", "blocked": True},
]


class NetworkIsolationTests(unittest.TestCase):
    def test_loopback_only_namespace_with_no_routes_and_blocked_egress_verifies(self):
        report = _evaluate_network_isolation(["lo"], ROUTE_HEADER, "", BLOCKED_PROBES)
        self.assertEqual(report["status"], "VERIFIED")
        self.assertEqual(report["interfaces"], ["lo"])
        self.assertFalse(report["default_ipv4_route"])
        self.assertFalse(report["default_ipv6_route"])

    def test_non_loopback_interface_blocks_offline_acceptance(self):
        report = _evaluate_network_isolation(["lo", "eth0"], ROUTE_HEADER, "", BLOCKED_PROBES)
        self.assertEqual(report["status"], "BLOCKED")

    def test_default_route_blocks_offline_acceptance(self):
        route = ROUTE_HEADER + "eth0 00000000 0100000A 0003 0 0 0 00000000 0 0 0\n"
        report = _evaluate_network_isolation(["lo"], route, "", BLOCKED_PROBES)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertTrue(report["default_ipv4_route"])

    def test_successful_external_probe_blocks_offline_acceptance(self):
        probes = [*BLOCKED_PROBES]
        probes[0] = {"target": "1.1.1.1:443", "blocked": False}
        report = _evaluate_network_isolation(["lo"], ROUTE_HEADER, "", probes)
        self.assertEqual(report["status"], "BLOCKED")

    def test_acceptance_offline_flag_fails_closed_without_current_namespace_isolation(self):
        args = SimpleNamespace(model_type="whisper", model_name="test-model", offline=True)
        blocked = {"status": "BLOCKED", "reason": "eth0/default route present"}
        with patch("senses_hearing.models.minicpm_o.adapter._verify_network_isolation", return_value=blocked):
            report = run(args)
        self.assertEqual(report["status"], "BLOCKED")
        self.assertEqual(report["network_isolation"]["status"], "BLOCKED")
        self.assertIn("scripts/run_network_denied.sh", report["error"])


    def test_network_denial_wrapper_fails_closed_when_unshare_is_missing(self):
        wrapper = ROOT / "scripts" / "run_network_denied.sh"
        with tempfile.TemporaryDirectory() as folder:
            bindir = Path(folder)
            uname = bindir / "uname"
            identity = bindir / "id"
            uname.write_text("#!/bin/sh\\nprintf Linux\\n", encoding="utf-8")
            identity.write_text("#!/bin/sh\\nprintf 1000\\n", encoding="utf-8")
            uname.chmod(0o755)
            identity.chmod(0o755)
            result = subprocess.run(
                ["/bin/bash", str(wrapper), "--", "true"],
                env={**os.environ, "PATH": str(bindir)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 3)
            self.assertIn("BLOCKED", result.stderr)

    def test_network_denial_wrapper_has_valid_shell_syntax(self):
        wrapper = ROOT / "scripts" / "run_network_denied.sh"
        self.assertTrue(wrapper.is_file())
        self.assertTrue(wrapper.stat().st_mode & 0o111)
        result = subprocess.run(["bash", "-n", str(wrapper)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
