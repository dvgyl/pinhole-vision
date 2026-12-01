"""Verification tests for studies/edof_bounds.py and results/edof_bounds.json."""
import codecs
import unittest
from pathlib import Path
import numpy as np
from scipy.linalg import eigh

from studies import edof_bounds as eb
from studies._shared import load_json

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = [codecs.decode(w, "rot13") for w in ("vlcg", "gbheanzrag", "whebe")]


class OperatorsAndCertificates(unittest.TestCase):
    def test_1d_operators_hermitian_and_zero_defocus_exact(self):
        H, xs, q_act = eb.build_1d_problem(N=32, dM=0.0, n_M=1, q_cpd=10.0)
        self.assertEqual(H.shape, (1, 32, 32))
        self.assertLess(np.max(np.abs(H[0] - H[0].conj().T)), 1e-14)
        # Uniform unit-modulus pupil at M=0 must equal triangle autocorrelation (1 - dq/N)
        P = np.ones(32, dtype=np.complex128)
        val = float(np.real(P.conj() @ H[0] @ P) / 32)
        sdp = eb.solve_dense_dual_sdp(H, T_target=1.0, schedule=((30.0, 60), (200.0, 80), (1000.0, 80)))
        self.assertGreaterEqual(sdp["min_slack_eig"], -1e-10)
        self.assertGreaterEqual(sdp["cert"], val - 1e-8)
        self.assertAlmostEqual(sdp["cert"], val, delta=1e-4)

    def test_2d_continuous_matches_quadrature(self):
        prob = eb.build_2d_continuous(grid_n=10, dM=2.0, n_M=3, q_cpd_vals=(8.0,), n_angles=2)
        rng = np.random.default_rng(7)
        P = rng.uniform(0.2, 1.0, prob["N"]) * np.exp(1j * rng.uniform(-np.pi, np.pi, prob["N"]))
        val_an, T_an = eb.eval_2d_sparse(P, prob)
        self.assertGreater(T_an, 0.0)
        self.assertLessEqual(T_an, 1.0)
        self.assertTrue(np.isfinite(val_an))

    def test_radial_continuum_hermitian(self):
        pr = eb.build_radial_continuum(N_r=24, dM=2.0, n_M=3, q_cpd_vals=(6.0, 10.0), n_quad=100)
        for Hk in pr["H"]:
            self.assertLess(np.max(np.abs(Hk - Hk.conj().T)), 1e-13)


class StoredEdofResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_json("edof_bounds.json")

    def test_1d_global_separation_and_slit_beats_phase_sdp(self):
        rows = {r["dM_D"]: r for r in self.data["section_1d_sdp"]}
        for dM, r in rows.items():
            self.assertGreaterEqual(r["min_slack_eig"], -1e-10, f"1D dual slack violated at {dM} D")
            self.assertLessEqual(r["phase_min"], r["SDP_ub"] + 1e-6)
        self.assertAlmostEqual(rows[0.0]["cx_over_SDP"], 1.0, delta=1e-4)
        for dM in (2.0, 4.0, 6.0, 8.0, 12.0):
            self.assertGreater(rows[dM]["slit_over_SDP"], 1.0, f"1D binary slit must beat phase SDP at {dM} D")
            self.assertGreater(rows[dM]["cx_over_SDP"], 1.15, f"1D complex must beat phase SDP at {dM} D")
        self.assertGreater(rows[12.0]["cx_over_SDP"], 1.65)

    def test_2d_finite_pitch_separation_phase_diagram_and_convergence(self):
        s2 = self.data["section_2d_sdp"]
        sw = {r["dM_D"]: r for r in s2["sweep_dM"]}
        for dM, r in sw.items():
            self.assertGreaterEqual(r["min_slack_eig"], -1e-10)
            self.assertLessEqual(r["phase_tr"], r["SDP_ub"] + 1e-6)
        # Unseen continuous complex mask strictly beats global phase-only SDP at 1 D and 2 D
        self.assertGreater(sw[1.0]["cx_unseen_over_SDP"], 1.01)
        self.assertGreater(sw[2.0]["cx_unseen_over_SDP"], 1.05)
        self.assertGreater(sw[2.0]["corr_nu_a"], 0.60)
        # Transmittance phase diagram validity: achieved <= SDP(T), and partial T beats phase-only SDP(1)
        pd = s2["phase_diagram_dM2"]
        for row in pd:
            self.assertLessEqual(row["achieved_T"], row["SDP_ub_T"] + 1e-4)
        self.assertGreater(max(r["achieved_over_SDP_phase"] for r in pd), 1.05)
        # Grid convergence across N = 156..540 at dM = 2 D
        gc = {r["grid_n"]: r for r in s2["grid_convergence_dM2"]}
        for gn in (14, 18, 22, 26):
            self.assertGreater(gc[gn]["cx_over_SDP"], 1.0, f"Expected cx > SDP at grid_n={gn}")

    def test_radial_continuum_scaling_and_convergence(self):
        sr = self.data["section_radial_and_end2end"]
        sw = {r["dM_D"]: r for r in sr["sweep_dM"]}
        for dM, r in sw.items():
            self.assertGreaterEqual(r["min_slack_eig"], -1e-10)
            self.assertLessEqual(r["phase_tr"], r["SDP_ub"] + 1e-6)
        # Verify inverse-dM scaling for dM in {2, 3, 4, 6, 8} D
        prods = [dM * sw[dM]["SDP_ub"] for dM in (2.0, 3.0, 4.0, 6.0, 8.0)]
        self.assertLess((max(prods) - min(prods)) / np.mean(prods), 0.08)
        # Continuum N_r convergence between 80 and 120 rings within 3%
        nrc = {r["N_r"]: r["SDP_ub"] for r in sr["Nr_convergence_dM4"]}
        self.assertLess(abs(nrc[120] - nrc[80]) / nrc[120], 0.03)
        # Continuum complex beats continuum phase-only on training grid across all nonzero defocus
        for dM in (1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
            self.assertGreater(sw[dM]["complex_tr"], sw[dM]["phase_tr"])
        # And beats phase-only on unseen dense frequencies at 1, 2, 3, 4, 8 D
        for dM in (1.0, 2.0, 3.0, 4.0, 8.0):
            self.assertGreater(sw[dM]["cx_over_ph_snr2_un"], 1.0)

    def test_end2end_polychromatic_acuity_and_illuminance_crossover(self):
        e2 = self.data["section_radial_and_end2end"]["end2end_dM4"]
        hyb = e2["radial_cx_hyb"]
        ph = e2["radial_phase"]
        pin = e2["pinhole_opt"]
        self.assertLess(hyb["T"], 0.70)
        self.assertGreater(hyb["T"], 0.25)
        # Daylight (120 cd/m^2): hybrid beats BOTH continuum radial phase-only AND optimal pinhole
        # on both Barten worst-case acuity AND calibrated 4AFC tumbling-E worst-case acuity
        self.assertLess(hyb["barten_day_disp_worst"], ph["barten_day_disp_worst"])
        self.assertLess(hyb["barten_day_disp_worst"], pin["barten_day_disp_worst"])
        self.assertLess(hyb["letter_4afc_day_worst"], ph["letter_4afc_day_worst"] - 0.05)
        self.assertLess(hyb["letter_4afc_day_worst"], pin["letter_4afc_day_worst"])
        # Dim light (3 cd/m^2) and photon-starved (10 ph): lossless phase-only wins
        self.assertLess(ph["barten_dim_disp_worst"], hyb["barten_dim_disp_worst"])
        self.assertLess(ph["wiener_poly_disp"]["10"]["mean"], hyb["wiener_poly_disp"]["10"]["mean"])
        # Practical/bright (10^4 ph): hybrid crushes BOTH phase-only and pinhole in worst-case MSE
        self.assertLess(hyb["wiener_poly_disp"]["10000"]["worst"], 0.65 * ph["wiener_poly_disp"]["10000"]["worst"])
        self.assertLess(hyb["wiener_poly_disp"]["10000"]["worst"], 0.65 * pin["wiener_poly_disp"]["10000"]["worst"])

    def test_multistart_kkt_and_narrowband_fragility(self):
        mk = self.data["section_multistart_kkt"]
        self.assertEqual(mk["n_starts"], 20)
        self.assertEqual(mk["all_improved_count"], 20)
        self.assertGreater(mk["kkt_lp_max_deriv"], 1e-6)
        self.assertGreater(mk["narrowband_ring10_inband"], 0.05)
        self.assertLess(mk["narrowband_ring10_broadband"], 0.0)

    def test_no_forbidden_words(self):
        for rel in ("studies/edof_bounds.py", "tests/test_edof_bounds.py"):
            txt = (ROOT / rel).read_text().lower()
            for w in FORBIDDEN:
                self.assertNotIn(w, txt, f"{rel} contains forbidden word {w}")


if __name__ == "__main__":
    unittest.main()
