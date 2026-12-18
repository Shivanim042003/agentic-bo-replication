"""Reaction-yield family rebuilt from the paper's appendix A.2 (eqs A.2-A.7, Table 5), for the agent runs.
ASSUMED (not in the paper): all widths; SCALE fitted per reaction to the paper's Sobol-40 median regret (Table 3)."""
import numpy as np
LO = np.array([0, 1, 0.1, 1, 6, 0.0]); HI = np.array([150, 10, 10, 180, 13, 1.0])
REACT = {"suzuki": (95, 70, 1.5, 3.5, 9.5, 0.45), "heck": (88, 120, 1.5, 2.0, 9.0, 0.10),
         "buchwald": (92, 100, 1.5, 1.5, 11.5, 0.03), "grignard": (80, 5, 1.5, 0.5, 8.0, 0.00)}
BASE = dict(sT_lo=15., sT_hi=10., sP=3., sc_lo=2., sc_hi=3., spH=1.5, sw=0.2, sint=0.15)
T0, TAU, BETA = 5.0, 40.0, 0.002
SCALE = {"suzuki": 1.427, "heck": 1.376, "buchwald": 1.178, "grignard": 1.279}
LEGEND = ("Parameters x0..x5 are each in [0, 1] and map linearly to: x0 = temperature in degrees Celsius (0-150); "
          "x1 = pressure in bar (1-10); x2 = catalyst loading in mol% (0.1-10); x3 = residence time in minutes (1-180); "
          "x4 = the aqueous-phase pH (6-13); x5 = the volume fraction of water in the solvent (0-1). "
          "The evaluation function returns f = minus the reaction yield in percent, so minimizing f maximizes the yield. IMPORTANT: every x value you send to evaluate must be a number between 0 and 1 (for example 0.43), never a physical value such as 6.6 or 120; the conversion to physical units is done for you. ")
CONTEXT = {
 "suzuki": "This is a Suzuki-Miyaura cross-coupling (an aryl bromide with an arylboronic acid, Pd(PPh3)4 catalyst) run in a THF/water mixture with a mild base. ",
 "heck": "This is a Mizoroki-Heck reaction (an aryl halide with an alkene, Pd(OAc)2 catalyst) run in an aprotic, largely anhydrous solvent with an amine base. ",
 "buchwald": "This is a Buchwald-Hartwig amination (an aryl halide with an amine, a Pd/phosphine-ligand catalyst) run under anhydrous conditions with a strong base such as sodium tert-butoxide. ",
 "grignard": "This is the formation/addition of a Grignard reagent (an organomagnesium halide) in anhydrous ether, initiated with a trace of iodine. "}


def make(name):
    ym, mT, mP, mc, mpH, mw = REACT[name]
    b = {k: v * SCALE[name] for k, v in BASE.items()}

    def f(u):
        u = np.atleast_2d(np.asarray(u, float)); x = LO + u * (HI - LO)
        T, P, c, t, pH, w = x.T
        sT = np.where(T < mT, b["sT_lo"], b["sT_hi"]); sc = np.where(c < mc, b["sc_lo"], b["sc_hi"])
        fT = np.exp(-.5 * ((T - mT) / sT) ** 2); fc = np.exp(-.5 * ((c - mc) / sc) ** 2)
        ft = (1 - np.exp(-np.maximum(t - T0, 0) / TAU)) / (1 - np.exp(-(180 - T0) / TAU))
        fP = np.exp(-.5 * ((P - mP) / b["sP"]) ** 2); fpH = np.exp(-.5 * ((pH - mpH) / b["spH"]) ** 2)
        fw = np.exp(-.5 * ((w - mw) / b["sw"]) ** 2)
        fint = np.exp(-.5 * ((w - mw + BETA * (T - mT)) / b["sint"]) ** 2)
        return ym * fT * fP * fc * ft * fpH * fw * fint
    return f, ym


def task_text(problem, budget):
    name = problem.replace("rx_", "")
    return CONTEXT[name] + LEGEND + "Your evaluation budget is %d. Begin." % budget
