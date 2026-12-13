"""
stochastic_da.py — two-stage stochastic day-ahead plan under the paper's market rules
(--stoch-mode da2).  The real-time stage stays deterministic (point forecast).

Paper rules (eqs. 7 and 9): all energy is settled at the real-time price; the DA plan
p^DA is the position the RT stage tracks with the penalty (gamma_i/2)(p - p^DA)^2 per
5-min step.  The two-stage DA problem of agent i is therefore

  stage 1 (here-and-now, same in every scenario):
      hourly DA import p^DA_k >= 0 and market participation u  (the DA bid),
  stage 2 (per scenario s, probability pi_s):
      hourly RT import q_{s,k}, battery, curtailment, electrolyzer load,
      paid at the scenario RT price lambda_{s,k}, plus the RT tracking penalty
      (dt_DA/dt_RT)*(gamma_i/2)(q_{s,k} - p^DA_k)^2   (= 12 RT steps per hour),

  min  sum_s pi_s sum_k [ (lambda_{s,k}/1000) q_{s,k} dt - r eta e_{s,k} dt
                          + 12 (gamma/2)(q_{s,k} - p^DA_k)^2 ]
  s.t. asset model per scenario (same as the deterministic DA model, q in place of p),
       daily product floor per scenario ('each') or on expectation ('expected'),
       p^DA in {0} U [L_min, P] via u (individual; GNE: aggregate, see below).

Scenarios: RT price = DA price point forecast (what the deterministic DA model, eq. 7,
uses as its price) + (actual hourly RT price - DA price forecast) of a randomly drawn
past day; solar and wind = DA point forecast + the same day's DA forecast errors (one
joint draw keeps the correlation).  With one zero-error scenario the problem reduces
exactly to the deterministic DA model (q = p^DA at the optimum).

GNE: MIQP-ADMM on the first-stage bid p^DA only (the coalition's DA market position);
the aggregate projection is the same optional-coalition projection as the
deterministic DA stage.

Simplifications (stated, not hidden): the stage-2 RT import has no Rule-B increment
gate and no hourly re-commitment (both exist in the simulated RT stage); stage 2 is
hourly, not 5-min.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from miqp_admm import _env, GNEResult, IndResult, _project_sc_agg
from agents import ElzAgent

MIP_GAP = 1e-3
TIME_LIMIT = 10.0
STATS = {'solves': 0, 'time_limit_hits': 0}
RT_STEPS_PER_HOUR = 12


def _solve_agent_2stage(ag: ElzAgent, H: int, dt: float, E_0: float,
                        lam: np.ndarray, g_ren: np.ndarray, prob: np.ndarray,
                        rho: float, z_i: np.ndarray, mu_i: np.ndarray,
                        l_min: float, h2_floor: str, p_elec_init: float = 0.0,
                        u_per_step: bool = False) -> dict:
    """lam, g_ren: (S,H); z_i, mu_i: (H,) ADMM terms on the first-stage bid."""
    S = lam.shape[0]
    h2dt = ag.r_h2 * ag.eta_kg_per_kwh * dt
    p_ub = ag.p_elec_max_kw + (ag.bat_p_ch_max_kw if ag.has_battery else 0.0)
    gam_h = RT_STEPS_PER_HOUR * ag.gamma            # tracking penalty per hour of deviation

    m = gp.Model(env=_env())
    m.setParam('OutputFlag', 0)
    m.setParam('MIPGap', MIP_GAP)
    m.setParam('TimeLimit', TIME_LIMIT)

    # stage 1: DA bid
    pda = m.addVars(H, lb=0.0, ub=float(p_ub), name='p_da')
    q = m.addVars(S, H, lb=0.0, ub=float(p_ub), name='q')
    if u_per_step:
        u = m.addVars(H, vtype=GRB.BINARY, name='u_k')
        uk = lambda k: u[k]                                   # noqa: E731
    else:
        u1 = m.addVar(vtype=GRB.BINARY, name='u')
        uk = lambda k: u1                                     # noqa: E731
    for k in range(H):
        m.addConstr(pda[k] >= float(l_min) * uk(k))
        m.addConstr(pda[k] <= float(p_ub) * uk(k))
        for s in range(S):                                    # out of market -> no RT import
            m.addConstr(q[s, k] >= float(l_min) * uk(k))
            m.addConstr(q[s, k] <= float(p_ub) * uk(k))

    # stage 2: asset model per scenario (as in the deterministic DA model)
    cv = m.addVars(S, H, lb=0.0, name='cv') if ag.has_renewable else None
    if cv is not None:
        for s in range(S):
            for k in range(H):
                m.addConstr(cv[s, k] <= max(0.0, float(g_ren[s, k])))
    pch = pdis = None
    if ag.has_battery:
        pch = m.addVars(S, H, lb=0.0, ub=ag.bat_p_ch_max_kw, name='pch')
        pdis = m.addVars(S, H, lb=0.0, ub=ag.bat_p_dis_max_kw, name='pdis')
        E = m.addVars(S, H + 1, lb=0.0, ub=ag.bat_cap_kwh, name='E')
        dd = m.addVars(S, H, vtype=GRB.BINARY, name='d')
        for s in range(S):
            m.addConstr(E[s, 0] == float(E_0))
            for k in range(H):
                m.addConstr(pch[s, k] <= ag.bat_p_ch_max_kw * dd[s, k])
                m.addConstr(pdis[s, k] <= ag.bat_p_dis_max_kw * (1 - dd[s, k]))
                m.addConstr(E[s, k + 1] == E[s, k] + ag.bat_eta_ch * pch[s, k] * dt
                            - pdis[s, k] / ag.bat_eta_dis * dt)
    pe = m.addVars(S, H, lb=0.0, ub=ag.p_elec_max_kw, name='p_elec')
    ramp = ag.ramp_rate_kw_per_hr * dt
    ramp_binding = ramp < ag.p_elec_max_kw
    for s in range(S):
        for k in range(H):
            m.addConstr(pe[s, k] == q[s, k] + float(g_ren[s, k])
                        - (cv[s, k] if cv is not None else 0.0)
                        + (pdis[s, k] if pdis is not None else 0.0)
                        - (pch[s, k] if pch is not None else 0.0))
            if ramp_binding:
                prev = pe[s, k - 1] if k > 0 else float(p_elec_init)
                m.addConstr(pe[s, k] - prev <= ramp)
                m.addConstr(prev - pe[s, k] <= ramp)
    if ag.h2_target_kg_day > 0:
        if h2_floor == 'each':
            for s in range(S):
                m.addConstr(gp.quicksum(pe[s, k] for k in range(H)) * ag.eta_kg_per_kwh * dt
                            >= ag.h2_target_kg_day)
        else:
            m.addConstr(gp.quicksum(float(prob[s]) * pe[s, k] for s in range(S) for k in range(H))
                        * ag.eta_kg_per_kwh * dt >= ag.h2_target_kg_day)

    # expected cost: energy at RT price - product revenue (+ battery/curtailment terms,
    # exactly as the deterministic model) + RT tracking penalty; ADMM terms on p_da.
    obj = gp.QuadExpr()
    for s in range(S):
        w = float(prob[s])
        for k in range(H):
            c = (float(lam[s, k]) / 1000.0 - ag.r_h2 * ag.eta_kg_per_kwh) * dt
            obj.add(w * c * q[s, k])
            obj.add(w * 0.5 * gam_h * (q[s, k] - pda[k]) * (q[s, k] - pda[k]))
            if pdis is not None:
                obj.add(-w * h2dt * pdis[s, k])
                obj.add(w * (h2dt / (ag.bat_eta_ch * ag.bat_eta_dis)) * pch[s, k])
            if cv is not None:
                obj.add(w * h2dt * cv[s, k])
    for k in range(H):
        obj.add(0.5 * rho * pda[k] * pda[k] + (float(mu_i[k]) - rho * float(z_i[k])) * pda[k])
    m.setObjective(obj, GRB.MINIMIZE)
    m.optimize()
    STATS['solves'] += 1
    STATS['time_limit_hits'] += int(m.Status == GRB.TIME_LIMIT)
    if m.SolCount == 0:
        raise RuntimeError(f'two-stage DA infeasible for {ag.name} (status {m.Status})')

    g = lambda v: np.array([[v[s, k].X for k in range(H)] for s in range(S)])   # noqa: E731
    Z = np.zeros((S, H))
    out = dict(p=np.array([pda[k].X for k in range(H)]), q=g(q), p_elec=g(pe),
               p_ch=g(pch) if pch is not None else Z, p_dis=g(pdis) if pdis is not None else Z,
               u=int(max(round(uk(k).X) for k in range(H))), obj=m.ObjVal)
    m.dispose()
    return out


def _expect(x, prob):
    """(S,H) -> (H,) probability-weighted mean over scenarios."""
    return np.asarray(prob) @ np.asarray(x)


def solve_individual_2stage(agents, lam, g_ren, prob, H, dt, bat_soc, l_min, h2_floor,
                            p_elec_init=None, dam_u_per_step=False) -> IndResult:
    """lam (S,H); g_ren (N,S,H).  Returns the DA bid p (N,H) and expected stage-2 plan."""
    N = len(agents)
    Z = np.zeros(H)
    res = [_solve_agent_2stage(ag, H, dt, float(bat_soc[i]), lam, g_ren[i], prob, 0.0, Z, Z,
                               l_min, h2_floor,
                               0.0 if p_elec_init is None else float(p_elec_init[i]),
                               dam_u_per_step) for i, ag in enumerate(agents)]
    E = lambda k: np.stack([_expect(r[k], prob) for r in res])    # noqa: E731
    return IndResult(p=np.stack([r['p'] for r in res]), p_ch=E('p_ch'), p_dis=E('p_dis'),
                     p_elec=E('p_elec'), u=np.array([r['u'] for r in res], dtype=int))


def solve_gne_2stage(agents, lam, g_ren, prob, H, dt, bat_soc, rho, max_iter, tol,
                     l_min, l_max, h2_floor, p_elec_init=None) -> GNEResult:
    """MIQP-ADMM on the first-stage DA bid (coalition DA position), as the deterministic
    DA stage: agent-level l_min = 0, aggregate projected onto {0} U [l_min, l_max]."""
    N = len(agents)
    lam_e = prob @ lam
    p = [np.clip(-(lam_e / 1000.0 - ag.r_h2 * ag.eta_kg_per_kwh) * dt / rho, 0.0, ag.p_elec_max_kw)
         for ag in agents]                                    # warm start as solve_gne
    z = [x.copy() for x in p]
    mu = [np.zeros(H) for _ in range(N)]
    res = [None] * N
    t_agents, s_star = [], None
    primal = dual = np.inf
    converged, itr = False, 0
    for itr in range(max_iter):
        z_prev = [x.copy() for x in z]
        t_it = np.zeros(N)
        for i, ag in enumerate(agents):
            t0 = time.perf_counter()
            res[i] = _solve_agent_2stage(ag, H, dt, float(bat_soc[i]), lam, g_ren[i], prob,
                                         rho, z[i], mu[i], 0.0, h2_floor,
                                         0.0 if p_elec_init is None else float(p_elec_init[i]))
            t_it[i] = time.perf_counter() - t0
            p[i] = res[i]['p']
        t_agents.append(t_it)
        V = np.stack([p[i] + mu[i] / rho for i in range(N)])
        agg = V.sum(axis=0)
        s_star = _project_sc_agg(agg, l_min, l_max)
        delta = (s_star - agg) / N
        for i in range(N):
            z[i] = V[i] + delta
            mu[i] = mu[i] + rho * (p[i] - z[i])
        primal = float(max(np.max(np.abs(p[i] - z[i])) for i in range(N)))
        dual = float(rho * max(np.max(np.abs(z[i] - z_prev[i])) for i in range(N)))
        converged = primal < tol and dual < tol
        if converged:
            break
    E = lambda k: np.stack([_expect(r[k], prob) for r in res])    # noqa: E731
    return GNEResult(p=np.stack([r['p'] for r in res]), p_ch=E('p_ch'), p_dis=E('p_dis'),
                     p_elec=E('p_elec'), u=np.array([r['u'] for r in res], dtype=int),
                     n_iter=itr + 1, converged=converged, primal_res=primal, dual_res=dual,
                     agg_proj=None if s_star is None else s_star.copy(),
                     t_agents=np.array(t_agents))
