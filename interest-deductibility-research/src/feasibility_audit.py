"""Phase 7 / Section 10: feasibility audit for a Q2+ empirical design.

Writes reports/research_feasibility_report.html, reports/policy_exposure_diagnostics.html,
reports/data_coverage_report.xlsx.

Decision criteria are fixed here BEFORE looking at results (pre-registration
style) and are not to be tuned to obtain a GO:

  NO-GO      < 150 non-financial firms with a defined main exposure, OR
             < 5% of those firms have positive simulated exposure, OR
             no pre-period (>= 3 years before 2017 and before 2019).
  GO         all of:
               >= 300 firms with defined exposure and >= 20 industry clusters
               10% <= share positive exposure <= 90%
               joint pre-trend test p >= 0.10 for investment and leverage
               MDE(investment) <= 0.25 SD of investment per 1 SD of exposure
               mechanism check: exposure x post predicts current tax burden with
                 expected sign at p < 0.05 (association only, not causal)
               policy scope verified (tax record) for >= 50% of firms
  CONDITIONAL GO otherwise (list of unmet conditions reported).
The mechanism check and event studies here are feasibility diagnostics only.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.common import PROCESSED, REPORTS, get_logger, now_utc
from src.reporting import Report

log = get_logger("feasibility_audit")


# ---------------------------------------------------------------- estimation
def demean(df: pd.DataFrame, cols: list[str], fes: list[str], tol=1e-10, maxit=500) -> pd.DataFrame:
    """Absorb multiple fixed effects by alternating projections."""
    x = df[cols].astype(float).copy()
    for _ in range(maxit):
        prev = x.copy()
        for fe in fes:
            x = x - x.groupby(df[fe]).transform("mean")
        if np.nanmax(np.abs((x - prev).values)) < tol:
            break
    return x


def fe_ols(df: pd.DataFrame, y: str, xs: list[str], fes: list[str], cluster: str) -> pd.DataFrame:
    d = df.dropna(subset=[y] + xs + fes + [cluster]).copy()
    # singleton removal for the first FE
    d = d[d.groupby(fes[0])[y].transform("size") > 1]
    if len(d) < 50:
        return pd.DataFrame()
    m = demean(d, [y] + xs, fes)
    Y, X = m[y].values, m[xs].values
    keep = np.abs(X).sum(axis=0) > 1e-12
    X, names = X[:, keep], [n for n, k in zip(xs, keep) if k]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ Y
    u = Y - X @ b
    G = d[cluster].nunique()
    meat = np.zeros((X.shape[1], X.shape[1]))
    for _, idx in d.groupby(cluster).indices.items():
        s = X[idx].T @ u[idx]
        meat += np.outer(s, s)
    n, k = len(Y), X.shape[1]
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    t = b / se
    p = 2 * stats.t.sf(np.abs(t), df=G - 1)
    out = pd.DataFrame({"term": names, "coef": b, "se": se, "t": t, "p": p})
    out.attrs.update(n=n, clusters=G, V=V)
    return out


def joint_wald(res: pd.DataFrame, terms: list[str]) -> float:
    if res.empty:
        return np.nan
    idx = [i for i, t in enumerate(res["term"]) if t in terms]
    if not idx:
        return np.nan
    b = res["coef"].values[idx]
    V = res.attrs["V"][np.ix_(idx, idx)]
    W = float(b @ np.linalg.pinv(V) @ b)
    q, G = len(idx), res.attrs["clusters"]
    F = W / q
    return float(stats.f.sf(F, q, G - 1))


def event_study(df, y, expo, ref_year, window, fes, cluster="firm_id"):
    d = df.copy()
    d["_e"] = d[expo]
    terms = []
    for yr in range(ref_year + window[0], ref_year + window[1] + 1):
        if yr == ref_year or yr not in set(d["fiscal_year"]):
            continue
        n = f"ev_{yr}"
        d[n] = d["_e"] * (d["fiscal_year"] == yr)
        terms.append(n)
    return fe_ols(d, y, terms, fes, cluster), terms


# ---------------------------------------------------------------- sections
def coverage(panel, q, master, universe):
    out = {}
    out["firms_by_exchange"] = panel.groupby("exchange", dropna=False)["ticker"].nunique().reset_index(name="firms") \
        if "exchange" in panel else pd.DataFrame()
    out["firms_by_industry"] = panel.groupby("icb_level_1", dropna=False)["ticker"].nunique().reset_index(name="firms") \
        if "icb_level_1" in panel else pd.DataFrame()
    out["firms_by_year"] = panel.groupby("fiscal_year")["ticker"].nunique().reset_index(name="firms")
    first = panel.groupby("ticker")["fiscal_year"].agg(["min", "max"])
    out["entry_exit"] = pd.DataFrame({"fiscal_year": sorted(panel["fiscal_year"].unique())})
    out["entry_exit"]["entrants"] = out["entry_exit"]["fiscal_year"].map(first["min"].value_counts()).fillna(0).astype(int)
    out["entry_exit"]["last_obs"] = out["entry_exit"]["fiscal_year"].map(first["max"].value_counts()).fillna(0).astype(int)
    pre17 = set(panel.loc[panel["fiscal_year"] < 2017, "ticker"])
    post17 = set(panel.loc[panel["fiscal_year"] >= 2017, "ticker"])
    pre19 = set(panel.loc[panel["fiscal_year"].between(2017, 2018), "ticker"])
    post20 = set(panel.loc[panel["fiscal_year"] >= 2020, "ticker"])
    out["pre_post"] = pd.DataFrame([
        {"reform": "ND20 2017", "pre": len(pre17), "post": len(post17), "both": len(pre17 & post17)},
        {"reform": "ND68 2019/2020", "pre(2017-18)": len(pre19), "post": len(post20), "both": len(pre19 & post20)}])
    summ = {"firms": panel["ticker"].nunique(), "firm_years": len(panel),
            "firm_quarters": len(q) if q is not None else 0,
            "universe_firms": universe["ticker"].nunique() if len(universe) else np.nan,
            "universe_only_supplementary": int((~universe["in_current_lists"]).sum()) if len(universe) else np.nan}
    return out, summ


def exposure_diagnostics(nf: pd.DataFrame) -> tuple[dict, Report]:
    rep = Report("Policy Exposure Diagnostics",
                 f"Simulated, predetermined exposure measures. Generated {now_utc()}. "
                 "Simulated deduction relief is not realised tax savings.")
    firm = nf.drop_duplicates("ticker").set_index("ticker")
    res = {}
    r = firm.get("interest_to_ebitda_2016")
    case = firm.get("exposure_case_2016")
    if r is not None:
        bins = pd.Series(np.select([case != "regular", r < 0.2, r <= 0.3, r > 0.3],
                                   ["EBITDA<=0 or missing", "<20%", "20-30%", ">30%"], "undefined"), index=firm.index)
        res["ratio_bins"] = bins.value_counts().rename_axis("interest/EBITDA (2016, gross)").reset_index(name="firms")
        rep.h2("Interest-to-EBITDA before ND20 (FY2016, gross interest, ND20 EBITDA proxy)")
        rep.table(res["ratio_bins"])
        rep.table(case.value_counts(dropna=False).rename_axis("exposure_case_2016").reset_index(name="firms"),
                  "Cases excluded from the main exposure are reported, not imputed.")
    for col, label in (("exposure_tightening_2017", "2017 tightening (baseline 2016)"),
                       ("exposure_relaxation_2020", "2020 relaxation, net-interest (baseline 2017-18)"),
                       ("exposure_relaxation_2020_upper", "2020 relaxation, upper bound"),
                       ("exposure_relaxation_2020_lower", "2020 relaxation, lower bound"),
                       ("exposure_relax_caponly_2020", "2020 cap-only (20->30%, gross base)")):
        if col not in firm:
            continue
        s = firm[col]
        cnt = pd.DataFrame([{"measure": label, "positive": int((s > 0).sum()), "zero": int((s == 0).sum()),
                             "negative": int((s < 0).sum()), "undefined": int(s.isna().sum()),
                             "mean": s.mean(), "p50": s.median(), "p90": s.quantile(.9), "max": s.max()}])
        res[col] = cnt
        rep.h2(label)
        rep.table(cnt)
        v = s.dropna()
        if len(v) > 5:
            fig, ax = plt.subplots(1, 3, figsize=(12, 3))
            ax[0].hist(v, bins=40, color="0.4"); ax[0].set_title("Histogram")
            pos = v[v > 0]
            if len(pos) > 5:
                xs = np.linspace(pos.min(), pos.max(), 200)
                ax[1].plot(xs, stats.gaussian_kde(pos)(xs), color="k"); ax[1].set_title("Density (positive values)")
            ax[2].boxplot(v, orientation="horizontal"); ax[2].set_title("Boxplot")
            for a in ax:
                a.spines[["top", "right"]].set_visible(False)
            rep.figure(fig, f"{label}: distribution across firms.")
            plt.close(fig)
        if "icb_level_1" in firm:
            g = firm.groupby("icb_level_1")[col]
            tbl = pd.DataFrame({"firms_defined": g.count(), "share_positive": g.apply(lambda x: (x > 0).mean()),
                                "sd": g.std()}).reset_index()
            tot = v.var(ddof=0)
            within = (firm[col] - g.transform("mean")).dropna().var(ddof=0)
            res[f"{col}_within_share"] = within / tot if tot > 0 else np.nan
            rep.table(tbl, f"By ICB level 1. Within-industry share of exposure variance: {res[f'{col}_within_share']:.3f}")
    return res, rep


def balance(nf: pd.DataFrame, expo: str, base_years) -> pd.DataFrame:
    b = nf[nf["fiscal_year"].isin(base_years)].groupby("ticker").mean(numeric_only=True)
    if expo not in b:
        return pd.DataFrame()
    grp = b[expo] > 0
    rows = []
    for c in ["firm_size", "leverage", "investment", "cash_holdings", "roa", "tangibility", "sales_growth",
              "current_tax_burden", "tobins_q_proxy"]:
        if c not in b:
            continue
        a, z = b.loc[grp, c].dropna(), b.loc[~grp & b[expo].notna(), c].dropna()
        if len(a) < 5 or len(z) < 5:
            continue
        sdiff = (a.mean() - z.mean()) / np.sqrt((a.var() + z.var()) / 2)
        rows.append({"variable": c, "mean_exposed": a.mean(), "mean_zero": z.mean(), "std_diff": sdiff,
                     "n_exposed": len(a), "n_zero": len(z),
                     "overlap_note": "poor" if abs(sdiff) > 0.25 else "acceptable"})
    return pd.DataFrame(rows)


def main():
    p = PROCESSED / "research_panel_annual.parquet"
    rep = Report("Research Feasibility Report",
                 f"Tax Shields and Real Investment: Vietnam's interest deductibility reform. Generated {now_utc()}.")
    rep.note("All estimates in this report are feasibility diagnostics. They are not research findings and "
             "should not be interpreted causally.")
    if not p.exists():
        from src.treatment_identification import access_summary, data_feasibility
        acc = access_summary()
        hist = any("only access from 2021" in (v.get("error") or "") for v in acc.get("probes", {}).values())
        verdict = "NO-GO with the current data source" if hist else "NOT ASSESSABLE"
        rep.h2(f"Verdict: {verdict}")
        rep.p("No research panel exists: no financial-statement observation could be retrieved. "
              "Econometric feasibility (overlap, pre-trends, power) is therefore not assessed, and no "
              "statement is made about the research question itself.")
        if acc:
            rep.h3("Evidence from the data-access audit")
            rep.table(pd.DataFrame([{"package": acc.get("package"), "service_start": acc.get("service_start"),
                                     "service_end": acc.get("service_end"),
                                     "service_active_at_audit": acc.get("service_active"),
                                     "get_financial_statement_in_runtime_sdk":
                                         (acc.get("runtime_methods") or {}).get("FundamentalAnalysis.get_financial_statement")}]))
            rep.table(pd.DataFrame([{"probe": k, **v} for k, v in acc.get("probes", {}).items()]))
            rep.table(data_feasibility(acc), "Reform-level identifiability given this data source.")
        if hist:
            rep.p("The provider states that package FiinQuant.Premium can only access data from 2021 onward. "
                  "The 2017 and 2019/2020 reforms require 2014-2018 baselines, so this package cannot support the "
                  "core design even after renewal. The verdict refers to the data source, not to the research idea. "
                  "Options: (a) a FiinGroup product/tier with full history (to be confirmed with FiinGroup: "
                  "info@fiinquant.vn); (b) audited FS collected from public disclosures (see "
                  "treatment_identification_assessment.html); (c) an alternative licensed database with 2013+ "
                  "separate statements.")
        rep.save(REPORTS / "econometric_feasibility_pilot.html")
        log.warning("no panel: feasibility not assessable")
        return
    panel = pd.read_parquet(p)
    qp = PROCESSED / "research_panel_quarterly.parquet"
    q = pd.read_parquet(qp) if qp.exists() else None
    master = pd.read_parquet(PROCESSED / "company_master.parquet") if (PROCESSED / "company_master.parquet").exists() else pd.DataFrame()
    universe = pd.read_parquet(PROCESSED / "universe.parquet") if (PROCESSED / "universe.parquet").exists() else pd.DataFrame()
    cov, summ = coverage(panel, q, master, universe)
    rep.h2("10.1 Sample coverage")
    rep.table(pd.DataFrame([summ]))
    for k, v in cov.items():
        rep.table(v, k.replace("_", " "))
    with pd.ExcelWriter(REPORTS / "data_coverage_report.xlsx") as xw:
        pd.DataFrame([summ]).to_excel(xw, sheet_name="summary", index=False)
        for k, v in cov.items():
            if len(v):
                v.to_excel(xw, sheet_name=k[:31], index=False)
        cv = panel.groupby("fiscal_year").agg(lambda s: s.notna().mean()).T if len(panel) else pd.DataFrame()
        cv.to_excel(xw, sheet_name="variable_coverage_by_year")

    nf = panel[panel["financial_firm"] != 1].copy()
    firm = nf.drop_duplicates("ticker")
    rep.h2("10.2 Treatment identification")
    scope = pd.DataFrame([{"verified_in_scope": int((firm["policy_scope_verified"] == 1).sum()),
                           "verified_out_of_scope": int((firm["policy_scope_verified"] == 0).sum()),
                           "proxy_only": int((firm["policy_scope_verified"].isna() & (firm["policy_scope_proxy"] == 1)).sum()),
                           "unknown": int((firm["policy_scope_unknown"] == 1).sum()), "firms": len(firm)}])
    rep.table(scope)
    rep.note("Firms with unknown scope are not assigned to the control group by default.")
    comp = nf[nf["fiscal_year"].between(2014, 2019)]
    rep.table(pd.DataFrame([{"share_ebitda_old_computable": comp["ebitda_old_proxy"].notna().mean(),
                             "share_net_interest_observed": comp["net_interest"].notna().mean(),
                             "share_net_interest_bounds": comp["net_interest_lower"].notna().mean(),
                             "share_da_missing": comp["flag_da_missing"].mean()}]),
              "Component availability, firm-years 2014-2019.")

    rep.h2("10.3 Exposure distribution")
    ex_res, ex_rep = exposure_diagnostics(nf)
    ex_rep.save(REPORTS / "policy_exposure_diagnostics.html")
    rep.p("See policy_exposure_diagnostics.html for histograms, densities and boxplots.")
    for k in ("exposure_tightening_2017", "exposure_relaxation_2020", "exposure_relaxation_2020_upper"):
        if k in ex_res:
            rep.table(ex_res[k], k)

    rep.h2("10.4 Econometric feasibility")
    conds, fails = {}, []
    main_expo = "exposure_tightening_2017"
    defined = firm[main_expo].notna().sum() if main_expo in firm else 0
    share_pos = (firm[main_expo] > 0).mean() if defined else 0
    share_pos = float((firm.loc[firm[main_expo].notna(), main_expo] > 0).mean()) if defined else 0.0
    n_ind = nf["industry_id"].nunique()
    conds["firms_with_main_exposure"] = int(defined)
    conds["industry_clusters"] = int(n_ind)
    conds["share_positive_exposure"] = share_pos
    bal = balance(nf, main_expo, [2014, 2015, 2016])
    rep.h3("Pre-policy covariate overlap (exposed vs zero exposure, 2014-2016 means)")
    rep.table(bal)

    nf["firm_id"] = nf["firm_id"].astype(str)
    nf["ind_year"] = nf["industry_id"].astype(str) + "_" + nf["fiscal_year"].astype(str)
    pretrend = {}
    es_tables = []
    for y in ("investment", "leverage", "cash_holdings", "current_tax_burden"):
        if y not in nf or main_expo not in nf:
            continue
        nf["_x"] = nf[main_expo] / nf.drop_duplicates("ticker")[main_expo].std()
        for fes, lab in ((["firm_id", "fiscal_year"], "firm+year FE"), (["firm_id", "ind_year"], "firm+industry-year FE")):
            res, terms = event_study(nf, y, "_x", 2016, (-4, 5), fes)
            if res.empty:
                continue
            pre = [t for t in terms if int(t[3:]) < 2016]
            pval = joint_wald(res, pre)
            pretrend[(y, lab)] = pval
            r2 = res.assign(outcome=y, spec=lab)
            r2.attrs = {}
            es_tables.append(r2)
            if lab == "firm+year FE":
                fig, ax = plt.subplots(figsize=(6, 3))
                yrs = [int(t[3:]) for t in res["term"]]
                ax.errorbar(yrs, res["coef"], yerr=1.96 * res["se"], fmt="o", color="k", capsize=3)
                ax.axhline(0, color="0.5", lw=.8); ax.axvline(2016.5, color="0.5", ls="--", lw=.8)
                ax.set_title(f"{y}: exposure(1 SD) x year, ref. 2016"); ax.spines[["top", "right"]].set_visible(False)
                rep.figure(fig, f"Event-study diagnostic for {y} ({lab}); joint pre-period p = {pval:.3f}. "
                                f"N = {res.attrs['n']}, clusters = {res.attrs['clusters']}.")
                plt.close(fig)
    if es_tables:
        rep.table(pd.concat(es_tables)[["outcome", "spec", "term", "coef", "se", "p"]], "Event-study coefficients.")
    # MDE: continuous DID, exposure (1 SD) x post, firm + year FE
    mde = {}
    for y in ("investment", "leverage"):
        if y not in nf or main_expo not in nf:
            continue
        d = nf[nf["fiscal_year"].between(2013, 2019)].copy()
        d["did"] = d["_x"] * d["post_2017"]
        r = fe_ols(d, y, ["did"], ["firm_id", "fiscal_year"], "firm_id")
        if r.empty:
            continue
        sd_y = d[y].std()
        mde[y] = {"se": r["se"].iloc[0], "MDE_80pct_5pct": 2.8 * r["se"].iloc[0],
                  "MDE_in_SD_of_outcome": 2.8 * r["se"].iloc[0] / sd_y if sd_y > 0 else np.nan,
                  "N": r.attrs["n"], "clusters": r.attrs["clusters"]}
    rep.h3("Minimum detectable effect (continuous DID, 1 SD exposure x post-2017, 2013-2019)")
    rep.table(pd.DataFrame(mde).T.reset_index(names="outcome"),
              "Analytic MDE = 2.8 x clustered SE (80% power, 5% two-sided), using the realised residual structure.")
    # mechanism association
    mech = {}
    if "current_tax_burden" in nf and main_expo in nf:
        d = nf[nf["fiscal_year"].between(2013, 2019)].copy()
        d["did"] = d["_x"] * d["post_2017"]
        r = fe_ols(d, "current_tax_burden", ["did"], ["firm_id", "fiscal_year"], "firm_id")
        if not r.empty:
            mech = {"coef": r["coef"].iloc[0], "se": r["se"].iloc[0], "p": r["p"].iloc[0]}
    rep.h3("Mechanism association: exposure x post-2017 on current tax burden")
    rep.table(pd.DataFrame([mech]) if mech else pd.DataFrame(),
              "Expected sign: positive (disallowed interest raises taxable income). Association only.")

    # ---------------- verdict
    verified_share = float((firm["policy_scope_verified"] == 1).mean()) if len(firm) else 0
    pre_ok = all(pretrend.get((y, "firm+year FE"), 0) >= 0.10 for y in ("investment", "leverage"))
    mde_ok = mde.get("investment", {}).get("MDE_in_SD_of_outcome", np.inf) <= 0.25
    mech_ok = bool(mech) and mech["coef"] > 0 and mech["p"] < 0.05
    pre_years = nf.loc[nf["fiscal_year"] < 2017, "fiscal_year"].nunique()
    if defined < 150 or share_pos < 0.05 or pre_years < 3:
        verdict = "NO-GO"
    else:
        checks = {"defined>=300 and clusters>=20": defined >= 300 and n_ind >= 20,
                  "10%<=share positive<=90%": 0.10 <= share_pos <= 0.90,
                  "pre-trend p>=0.10 (investment, leverage)": pre_ok,
                  "MDE(investment)<=0.25 SD": mde_ok,
                  "mechanism: exposure x post -> tax burden (+, p<0.05)": mech_ok,
                  "scope verified for >=50% firms": verified_share >= 0.5}
        fails = [k for k, v in checks.items() if not v]
        verdict = "GO" if not fails else "CONDITIONAL GO"
    rep.h2(f"Verdict: {verdict}")
    rep.table(pd.DataFrame([{**conds, "verified_scope_share": verified_share, "pre_years_before_2017": pre_years,
                             "pretrend_p": str({f"{k[0]} ({k[1]})": round(v, 3) for k, v in pretrend.items()})}]))
    if fails:
        rep.p("Unmet conditions: " + "; ".join(fails) + ".")
    rep.save(REPORTS / "econometric_feasibility_pilot.html")
    log.info("verdict: %s", verdict)


if __name__ == "__main__":
    main()
