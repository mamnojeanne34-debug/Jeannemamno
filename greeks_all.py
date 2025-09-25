
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Greeks – Alles in einem Programm (OOP, Tests, Plots
Enthält:
- Instrument: EuropeanOption (Dataclass)
- Modelle: BlackScholesModel, BinomialTreeModel (CRR/JR), MonteCarloModel
- price_and_greeks(...) -> Dict[str, float] mit {price, delta, gamma, vega, theta, rho}
- Unittests (unittest) für alle Implementierungen
- Plot-Helfer: Delta/Gamma/Vega/Theta/Rho vs. S (Matplotlib, eine Figure pro Plot, keine Farben gesetzt)
- CLI:
    --example    : Beispielberechnung ausgeben
    --plot       : Plots speichern (Parameter per CLI änderbar)
    --test       : Unittests ausführen
"""

# pylint: disable=invalid-name,too-many-arguments,too-many-locals,too-many-branches,too-many-statements

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import math
import random
import argparse
import sys
import unittest

__all__ = [
    "EuropeanOption",
    "BlackScholesModel",
    "BinomialTreeModel",
    "MonteCarloModel",
    "make_greek_plots",
    "run_example",
    "run_tests",
    "main",
]

# -----------------------------
# Utilities (Normalverteilung)
# -----------------------------

SQRT_2PI = math.sqrt(2.0 * math.pi)
EPS = 1e-15  # numerischer Schutz

def norm_pdf(x: float) -> float:
    """Dichte φ(x) der Standardnormalverteilung."""
    return math.exp(-0.5 * x * x) / SQRT_2PI

def norm_cdf(x: float) -> float:
    """Verteilungsfunktion Φ(x) der Standardnormalverteilung via Fehlerfunktion."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def clamp01(x: float) -> float:
    """Begrenze x in das Intervall [0, 1]."""
    return max(0.0, min(1.0, x))

# -----------------------------
# Instrument
# -----------------------------

@dataclass
class EuropeanOption:
    """Europäische Option inkl. kontinuierlicher Dividendenrendite q."""
    S: float      # Spot
    K: float      # Strike
    r: float      # risikofreier Zins (kont. Verzinsung)
    sigma: float  # Volatilität (annualisiert)
    T: float      # Restlaufzeit [Jahre]
    q: float = 0.0  # kontinuierliche Dividendenrendite
    call: bool = True  # True=Call, False=Put

# -----------------------------
# Modelle
# -----------------------------

@dataclass
class BlackScholesModel:
    """Black–Scholes (mit kontinuierlicher Dividendenrendite q)."""

    def price_and_greeks(self, opt: EuropeanOption) -> Dict[str, float]:
        """
        Preis und Greeks (Delta, Gamma, Vega, Theta, Rho) per geschlossener Form.
        Degenerierte Fälle (T<=0, sigma<=0, S<=0, K<=0) werden konservativ behandelt.
        """
        S, K, r, sigma, T, q, call = opt.S, opt.K, opt.r, opt.sigma, opt.T, opt.q, opt.call

        if T <= 0.0 or sigma <= 0.0 or S <= 0.0 or K <= 0.0:
            intrinsic = max(0.0, (S*math.exp(-q*T) - K*math.exp(-r*T))) if call else                             max(0.0, (K*math.exp(-r*T) - S*math.exp(-q*T)))
            return {"price": intrinsic, "delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}

        sqrtT = math.sqrt(T)
        d1 = (math.log(S/K) + (r - q + 0.5*sigma*sigma)*T) / (sigma*sqrtT)
        d2 = d1 - sigma*sqrtT

        if call:
            price = S*math.exp(-q*T)*norm_cdf(d1) - K*math.exp(-r*T)*norm_cdf(d2)
            delta = math.exp(-q*T)*norm_cdf(d1)
            rho = K*T*math.exp(-r*T)*norm_cdf(d2)
            theta = (-S*norm_pdf(d1)*sigma*math.exp(-q*T)/(2*sqrtT)
                     - r*K*math.exp(-r*T)*norm_cdf(d2)
                     + q*S*math.exp(-q*T)*norm_cdf(d1))
        else:
            price = K*math.exp(-r*T)*norm_cdf(-d2) - S*math.exp(-q*T)*norm_cdf(-d1)
            delta = -math.exp(-q*T)*norm_cdf(-d1)
            rho = -K*T*math.exp(-r*T)*norm_cdf(-d2)
            theta = (-S*norm_pdf(d1)*sigma*math.exp(-q*T)/(2*sqrtT)
                     + r*K*math.exp(-r*T)*norm_cdf(-d2)
                     - q*S*math.exp(-q*T)*norm_cdf(-d1))

        gamma = math.exp(-q*T)*norm_pdf(d1)/(max(EPS, S)*max(EPS, sigma)*sqrtT)
        vega = S*math.exp(-q*T)*norm_pdf(d1)*sqrtT

        return {"price": price, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

@dataclass
class BinomialTreeModel:
    """
    CRR-/JR-Binomialbaum. Preis via Backward Induction; Greeks via Finite Differences.

    Parameter:
      steps : Anzahl Zeitschritte
      method: "CRR" oder "JR"
    """
    steps: int = 200
    method: str = "CRR"  # oder "JR"

    def price_and_greeks(
        self,
        opt: EuropeanOption,
        bump: float = 1e-4,
        bump_vol: float = 1e-4,
        bump_rate: float = 1e-4,
    ) -> Dict[str, float]:
        """Preis & Greeks via Baum + Bump-and-Revalue."""
        base = self._price(opt)

        # Delta/Gamma via S-Bumps
        up = self._price(EuropeanOption(opt.S*(1.0 + bump), opt.K, opt.r, opt.sigma, opt.T, opt.q, opt.call))
        dn = self._price(EuropeanOption(opt.S*(1.0 - bump), opt.K, opt.r, opt.sigma, opt.T, opt.q, opt.call))
        denom_S = max(EPS, opt.S*2.0*bump)
        delta = (up - dn) / denom_S
        gamma = (up - 2.0*base + dn) / (max(EPS, opt.S*bump)**2)

        # Vega via σ-Bump
        v_up = self._price(EuropeanOption(opt.S, opt.K, opt.r, opt.sigma*(1.0 + bump_vol), opt.T, opt.q, opt.call))
        denom_sigma = max(EPS, opt.sigma*bump_vol)
        vega = (v_up - base) / denom_sigma

        # Rho via r-Bump
        r_up = self._price(EuropeanOption(opt.S, opt.K, opt.r*(1.0 + bump_rate), opt.sigma, opt.T, opt.q, opt.call))
        denom_r = max(EPS, (opt.r if opt.r != 0.0 else 1.0)*bump_rate)
        rho = (r_up - base) / denom_r

        # Theta via kleiner ΔT (einseitig)
        dt = max(opt.T*1e-4, 1.0/36500.0)
        T2 = max(1e-8, opt.T - dt)
        th = self._price(EuropeanOption(opt.S, opt.K, opt.r, opt.sigma, T2, opt.q, opt.call))
        theta = (th - base) / (-dt)

        return {"price": base, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

    def _price(self, opt: EuropeanOption) -> float:
        """Preis einer europäischen Option via Binomialbaum."""
        S, K, r, sigma, T, q, call = opt.S, opt.K, opt.r, opt.sigma, opt.T, opt.q, opt.call
        if self.steps <= 0 or T <= 0.0:
            intrinsic = max(0.0, S*math.exp(-q*T) - K*math.exp(-r*T)) if call else                             max(0.0, K*math.exp(-r*T) - S*math.exp(-q*T))
            return intrinsic

        dt = T / self.steps
        if self.method == "CRR":
            u = math.exp(sigma*math.sqrt(dt))
            d = 1.0 / u
            a = math.exp((r - q)*dt)
            p = (a - d) / (u - d)
        else:  # Jarrow–Rudd
            u = math.exp((r - q - 0.5*sigma*sigma)*dt + sigma*math.sqrt(dt))
            d = math.exp((r - q - 0.5*sigma*sigma)*dt - sigma*math.sqrt(dt))
            p = 0.5

        p = clamp01(p)
        disc = math.exp(-r*dt)

        # Terminale Payoffs
        prices = [S * (u**j) * (d**(self.steps - j)) for j in range(self.steps + 1)]
        if call:
            vals = [max(0.0, s - K) for s in prices]
        else:
            vals = [max(0.0, K - s) for s in prices]

        # Backward Induction
        for _ in range(self.steps, 0, -1):
            vals = [disc * (p*vals[i+1] + (1.0 - p)*vals[i]) for i in range(len(vals) - 1)]
        return vals[0]

@dataclass
class MonteCarloModel:
    """
    Monte-Carlo-Pricing unter GBM; antithetische Variaten optional.
    Greeks via bump-and-revalue.
    """
    paths: int = 20000
    antithetic: bool = True
    seed: Optional[int] = 42

    def price_and_greeks(
        self,
        opt: EuropeanOption,
        bump: float = 1e-3,
        bump_vol: float = 1e-3,
        bump_rate: float = 1e-4,
    ) -> Dict[str, float]:
        """Preis & Greeks via Simulation + Bump-and-Revalue."""
        base = self._price(opt)

        # Delta/Gamma via S-Bumps
        up = self._price(EuropeanOption(opt.S*(1.0 + bump), opt.K, opt.r, opt.sigma, opt.T, opt.q, opt.call))
        dn = self._price(EuropeanOption(opt.S*(1.0 - bump), opt.K, opt.r, opt.sigma, opt.T, opt.q, opt.call))
        denom_S = max(EPS, opt.S*2.0*bump)
        delta = (up - dn) / denom_S
        gamma = (up - 2.0*base + dn) / (max(EPS, opt.S*bump)**2)

        # Vega via σ-Bump
        v_up = self._price(EuropeanOption(opt.S, opt.K, opt.r, opt.sigma*(1.0 + bump_vol), opt.T, opt.q, opt.call))
        denom_sigma = max(EPS, opt.sigma*bump_vol)
        vega = (v_up - base) / denom_sigma

        # Rho via r-Bump
        r_up = self._price(EuropeanOption(opt.S, opt.K, opt.r*(1.0 + bump_rate), opt.sigma, opt.T, opt.q, opt.call))
        denom_r = max(EPS, (opt.r if opt.r != 0.0 else 1.0)*bump_rate)
        rho = (r_up - base) / denom_r

        # Theta via kleiner ΔT
        dt = max(opt.T*1e-4, 1.0/36500.0)
        T2 = max(1e-8, opt.T - dt)
        th = self._price(EuropeanOption(opt.S, opt.K, opt.r, opt.sigma, T2, opt.q, opt.call))
        theta = (th - base) / (-dt)

        return {"price": base, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

    def _price(self, opt: EuropeanOption) -> float:
        """Monte-Carlo-Schätzer des Optionspreises (europäisch)."""
        S0, K, r, sigma, T, q, call = opt.S, opt.K, opt.r, opt.sigma, opt.T, opt.q, opt.call

        rng = random.Random(self.seed) if self.seed is not None else random.Random()

        def randn() -> float:
            """Standardnormal (Box–Muller)."""
            u1 = max(EPS, rng.random())
            u2 = max(EPS, rng.random())
            return math.sqrt(-2.0*math.log(u1)) * math.cos(2.0*math.pi*u2)

        n = max(1, int(self.paths))
        payoffs = []
        half = n // 2 if self.antithetic else n
        drift = (r - q - 0.5*sigma*sigma) * T
        volT = sigma * math.sqrt(T) if T > 0.0 else 0.0

        for _ in range(half):
            z = randn()
            zs = (z, -z) if self.antithetic else (z,)
            for zz in zs:
                ST = S0 * math.exp(drift + volT*zz)
                payoff = (ST - K) if call else (K - ST)
                payoffs.append(max(0.0, payoff))

        disc = math.exp(-r*T)
        return disc * (math.fsum(payoffs) / len(payoffs))

# -----------------------------
# Plotting
# -----------------------------

def make_greek_plots(
    filename_prefix: str = "greek",
    model_name: str = "bs",
    S_min: float = 50.0,
    S_max: float = 150.0,
    n: int = 120,
    K: float = 100.0,
    r: float = 0.02,
    sigma: float = 0.25,
    T: float = 1.0,
    q: float = 0.01,
    call: bool = True,
) -> None:
    """
    Erzeuge Plots für Delta, Gamma, Vega, Theta, Rho vs. S.

    - Eine Figure pro Plot (Matplotlib), ohne Farb-/Stylevorgaben.
    - Modellwahl: "bs" (Black-Scholes), "bt" (Binomial), "mc" (Monte Carlo).
    """
    import numpy as np  # lazy import, nur fürs Plotten
    import matplotlib.pyplot as plt

    opt_kwargs = dict(K=K, r=r, sigma=sigma, T=T, q=q, call=call)

    name = model_name.lower()
    if name in ("bs", "black", "blackscholes", "black-scholes"):
        model = BlackScholesModel()
    elif name in ("bt", "binomial", "tree"):
        model = BinomialTreeModel(steps=600)
    elif name in ("mc", "montecarlo", "monte-carlo"):
        model = MonteCarloModel(paths=60000, antithetic=True, seed=7)
    else:
        raise ValueError("Unbekannter Modellname. Erlaubt: bs | bt | mc")

    for greek in ["delta", "gamma", "vega", "theta", "rho"]:
        Ss = np.linspace(S_min, S_max, int(max(2, n)))
        ys = []
        for S in Ss:
            opt = EuropeanOption(S=float(S), **opt_kwargs)
            ys.append(model.price_and_greeks(opt)[greek])

        plt.figure()
        plt.plot(Ss, ys, linewidth=2.0)
        plt.xlabel("Underlying price S")
        plt.ylabel(greek.capitalize())
        plt.title(f"{greek.capitalize()} vs S ({model_name.upper()})")
        out = f"{filename_prefix}_{greek}_vs_S.png"
        plt.savefig(out, dpi=160, bbox_inches="tight")
        plt.close()

# -----------------------------
# Beispiel und CLI
# -----------------------------

def run_example() -> None:
    """Kleine Beispielrechnung für alle drei Modelle ausgeben."""
    opt = EuropeanOption(S=100, K=100, r=0.02, sigma=0.25, T=1.0, q=0.01, call=True)
    bs = BlackScholesModel().price_and_greeks(opt)
    bt = BinomialTreeModel(steps=1000).price_and_greeks(opt)
    mc = MonteCarloModel(paths=100000, antithetic=True, seed=123).price_and_greeks(opt)

    print("Beispiel (Call, S=100, K=100, r=2%, σ=25%, T=1, q=1%):")
    for name, res in (("Black-Scholes", bs), ("Binomial (CRR)", bt), ("Monte Carlo", mc)):
        print(
            f"- {name:16s}: "
            f"price={res['price']:.6f}, delta={res['delta']:.6f}, "
            f"gamma={res['gamma']:.6f}, vega={res['vega']:.6f}, "
            f"theta={res['theta']:.6f}, rho={res['rho']:.6f}"
        )

# -----------------------------
# Unit Tests (im selben File)
# -----------------------------

class TestBlackScholes(unittest.TestCase):
    """Unittests für Black-Scholes-Formeln."""

    def test_call_put_parity(self) -> None:
        opt_c = EuropeanOption(S=100, K=100, r=0.05, sigma=0.2, T=1.0, q=0.0, call=True)
        opt_p = EuropeanOption(S=100, K=100, r=0.05, sigma=0.2, T=1.0, q=0.0, call=False)
        bs = BlackScholesModel()
        pc = bs.price_and_greeks(opt_c)["price"]
        pp = bs.price_and_greeks(opt_p)["price"]
        lhs = pc - pp
        rhs = opt_c.S*math.exp(-opt_c.q*opt_c.T) - opt_c.K*math.exp(-opt_c.r*opt_c.T)
        self.assertAlmostEqual(lhs, rhs, places=10)

    def test_delta_range_call(self) -> None:
        opt = EuropeanOption(S=100, K=100, r=0.01, sigma=0.3, T=0.5, q=0.0, call=True)
        dlt = BlackScholesModel().price_and_greeks(opt)["delta"]
        self.assertTrue(0.0 < dlt < 1.0)

    def test_gamma_positive(self) -> None:
        opt = EuropeanOption(S=100, K=120, r=0.01, sigma=0.35, T=1.0, q=0.0, call=True)
        gam = BlackScholesModel().price_and_greeks(opt)["gamma"]
        self.assertGreater(gam, 0.0)

class TestBinomial(unittest.TestCase):
    """Unittests für den Binomialbaum (Preis & einfache Greek-Sanity)."""

    def test_binomial_matches_bs_price(self) -> None:
        opt = EuropeanOption(S=100, K=100, r=0.03, sigma=0.2, T=1.0, q=0.0, call=True)
        bs_price = BlackScholesModel().price_and_greeks(opt)["price"]
        bt_price = BinomialTreeModel(steps=1200).price_and_greeks(opt)["price"]
        self.assertLess(abs(bs_price - bt_price), 1e-2)

    def test_binomial_greeks_sanity(self) -> None:
        opt = EuropeanOption(S=100, K=100, r=0.02, sigma=0.25, T=1.0, q=0.0, call=True)
        res = BinomialTreeModel(steps=400).price_and_greeks(opt)
        self.assertTrue(0.0 < res["delta"] < 1.0)
        self.assertGreater(res["gamma"], 0.0)

class TestMonteCarlo(unittest.TestCase):
    """Unittests für Monte-Carlo-Schätzer & Greek-Bereiche."""

    def test_mc_close_to_bs(self) -> None:
        opt = EuropeanOption(S=100, K=100, r=0.01, sigma=0.2, T=1.0, q=0.0, call=True)
        target = BlackScholesModel().price_and_greeks(opt)["price"]
        mc = MonteCarloModel(paths=60000, seed=1)
        est = mc.price_and_greeks(opt)["price"]
        self.assertLess(abs(est - target), 0.5)

    def test_mc_greek_ranges(self) -> None:
        opt = EuropeanOption(S=100, K=90, r=0.02, sigma=0.25, T=0.75, q=0.0, call=True)
        res = MonteCarloModel(paths=40000, seed=7).price_and_greeks(opt)
        self.assertTrue(0.0 < res["delta"] < 1.0)
        self.assertGreater(res["gamma"], 0.0)

def run_tests() -> int:
    """Starte die im Modul definierten Unittests und liefere den Exit-Code."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1

# -----------------------------
# Main / CLI
# -----------------------------

def main(argv: Optional[list[str]] = None) -> None:
    """CLI für Beispielausgabe, Plots und Unittests."""
    parser = argparse.ArgumentParser(
        prog="greeks_all_in_one.py",
        description="Greeks OOP – Alles in einem Programm",
    )
    parser.add_argument("--example", action="store_true", help="Beispielberechnung ausgeben")
    parser.add_argument("--plot", action="store_true", help="Plots (Delta/Gamma/Vega/Theta/Rho vs. S) erzeugen")
    parser.add_argument("--model", default="bs", help="Modell für Plots: bs | bt | mc (Default: bs)")
    parser.add_argument("--S-min", type=float, default=50.0, dest="S_min", help="S-Minimum für Plots (Default 50)")
    parser.add_argument("--S-max", type=float, default=150.0, dest="S_max", help="S-Maximum für Plots (Default 150)")
    parser.add_argument("--n", type=int, default=120, help="Anzahl Stützstellen (Default 120)")
    parser.add_argument("--K", type=float, default=100.0, help="Strike (Default 100)")
    parser.add_argument("--r", type=float, default=0.02, help="Zinssatz r (Default 0.02)")
    parser.add_argument("--sigma", type=float, default=0.25, help="Volatilität σ (Default 0.25)")
    parser.add_argument("--T", type=float, default=1.0, help="Laufzeit T in Jahren (Default 1.0)")
    parser.add_argument("--q", type=float, default=0.01, help="Dividendenrendite q (Default 0.01)")
    parser.add_argument("--put", action="store_true", help="Put statt Call (Default Call)")
    parser.add_argument("--test", action="store_true", help="Unit-Tests ausführen")
    parser.add_argument("--prefix", default="greek", help="Datei-Präfix für Plot-Dateien")

    args = parser.parse_args(argv)

    if args.test:
        exit_code = run_tests()
        sys.exit(exit_code)

    if args.example:
        run_example()

    if args.plot:
        make_greek_plots(
            filename_prefix=args.prefix,
            model_name=args.model,
            S_min=args.S_min,
            S_max=args.S_max,
            n=args.n,
            K=args.K,
            r=args.r,
            sigma=args.sigma,
            T=args.T,
            q=args.q,
            call=not args.put,
        )
        print(f"Plots gespeichert als: {args.prefix}_<greek>_vs_S.png")

    if not (args.test or args.example or args.plot):
        # Standard: kleine Demo + Hinweis auf CLI
        print(
            "Nutze --example für Beispiel, --plot für Plots oder --test für Unit-Tests.\n"
            "Beispiel:\n"
            "  python greeks_all_in_one.py --example\n"
            "  python greeks_all_in_one.py --plot --model bs --prefix out --S-min 50 --S-max 150 --n 120\n"
            "  python greeks_all_in_one.py --test\n"
        )


if __name__ == "__main__":
    main()
