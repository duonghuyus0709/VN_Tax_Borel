"""free_source_comparison.csv and free_source_capability_report.html.

Every statement in SOURCES was checked on 2026-12-01 (see 'evidence'). Coverage
numbers are computed from the document manifest and extraction outputs.
"""
from __future__ import annotations

import pandas as pd

from src.common import METADATA, PROCESSED, REPORTS, now_utc
from src.reporting import Report

SOURCES = [
    {"source": "CafeF public 'Tài liệu' page + CDN documents", "status": "USED (primary)",
     "access": "public page rendered in headless browser; static PDF files on cafefnew.mediacdn.vn",
     "licence_terms": "no terms of use published (404 on terms URLs); robots.txt 'Allow: /'; © VCCorp; documents are issuers' own disclosures",
     "history": "HPG documents back to 2006; pilot firms: annual separate & consolidated 2013-2025; quarterly to Q3/2026",
     "separate_vs_consolidated": "yes (row labels: 'công ty mẹ' / 'hợp nhất'); verified against the scope printed in each PDF",
     "delisted_firms": "yes: 5/5 HOSE 2026 delistings still have full document history",
     "evidence": "src/providers/cafef_provider.py; data/raw/providers/cafef/listing_*.json"},
    {"source": "CafeF financial tables (cafef.vn/du-lieu/bao-cao-tai-chinh/...)", "status": "NOT USED",
     "access": "tables are filled by JavaScript from apiweb.cafef.vn (undocumented JSON back-end)",
     "licence_terms": "as above", "history": "not assessed", "separate_vs_consolidated": "no selector found on page",
     "delisted_firms": "not assessed", "evidence": "page inspection; lmdat/cafef-financial-mcp source (MIT) calls apiweb.cafef.vn"},
    {"source": "BuiHang-stp/Crawl-CafeF-Data (GitHub)", "status": "NOT USED",
     "access": "Selenium over the CafeF table pages", "licence_terms": "no LICENSE file in repository",
     "history": "README claims 2010-2024", "separate_vs_consolidated": "not distinguished in README",
     "delisted_firms": "unknown", "evidence": "repository cloned and read"},
    {"source": "lmdat/cafef-financial-mcp (GitHub)", "status": "NOT USED",
     "access": "Node MCP calling apiweb.cafef.vn/api/v1|v2/BCTC/*", "licence_terms": "MIT (code only; no data rights)",
     "history": "not assessed", "separate_vs_consolidated": "not assessed", "delisted_firms": "not assessed",
     "evidence": "src/cafefClient.ts endpoints"},
    {"source": "Vnstock generation 6 (Community)", "status": "NOT USED (requires user key)",
     "access": "statements only via source 'fhsc' with the user's own FHSC API key; Community returns level-1 items only",
     "licence_terms": "Community: personal, study and research use; no data rights granted; generations <6 stopped 10/11/2026",
     "history": "not stated by docs ('tuỳ nguồn và tuỳ mã')", "separate_vs_consolidated": "no selector documented",
     "delisted_firms": "not assessed", "evidence": "vnstocks.com docs v6 and licence page; thinh-vu/vnstock LICENSE.md"},
    {"source": "vnstock-hq/vnstock-agent-guide (GitHub)", "status": "NOT AVAILABLE",
     "access": "repository not found (git clone: 'repository not found')", "licence_terms": "-", "history": "-",
     "separate_vs_consolidated": "-", "delisted_firms": "-", "evidence": "git clone 2026-12-01"},
    {"source": "data.thebulltrust.com VN500 workbook", "status": "USED (cross-check only)",
     "access": "direct public download", "licence_terms": "CC BY 4.0 stated by portal; upstream 'vnstock / VCI (FiinTrade)'",
     "history": "annual 2018-2025 statements; daily prices 2021-2026; average annual price 2016-2026",
     "separate_vs_consolidated": "consolidated only", "delisted_firms": "no (current VN500)",
     "evidence": "data/raw/thebulltrust/VN500_Full_Database.xlsx ('Thông_Tin' sheet)"},
    {"source": "HOSE listing registers (hsx.vn)", "status": "USED (universe, partial)",
     "access": "public pages rendered; robots.txt allows all",
     "licence_terms": "not reviewed beyond robots.txt", "history": "listed register 360 stocks (listing dates 2000-2026, may be truncated by pagination); delisting register covers only recent items (5 stocks, 2026)",
     "separate_vs_consolidated": "-", "delisted_firms": "recent only", "evidence": "data/raw/providers/hose_listing/*.csv"},
    {"source": "HNX / UPCoM disclosure (hnx.vn)", "status": "NOT TESTED", "access": "no robots.txt (404)",
     "licence_terms": "-", "history": "-", "separate_vs_consolidated": "-", "delisted_firms": "-", "evidence": "-"},
    {"source": "finance.vietstock.vn", "status": "NOT USED", "access": "robots.txt disallows /export",
     "licence_terms": "not reviewed", "history": "-", "separate_vs_consolidated": "-", "delisted_firms": "-", "evidence": "robots.txt"},
    {"source": "FiinQuantX (licensed)", "status": "BLOCKED", "access": "service expired 30/11/2026; package limited to 2021+",
     "licence_terms": "commercial; budget 0", "history": "2021+ only", "separate_vs_consolidated": "API parameter (unusable)",
     "delisted_firms": "-", "evidence": "data/metadata/api_capability_report.json"},
]


def main():
    comp = pd.DataFrame(SOURCES)
    comp["checked_on"] = "2026-12-01"
    comp.to_csv(REPORTS / "free_source_comparison.csv", index=False)
    rep = Report("Free Source Capability Report", f"Generated {now_utc()}. Data purchase budget: 0 VND.")
    rep.h2("Sources examined")
    rep.table(comp[["source", "status", "access", "licence_terms", "history", "separate_vs_consolidated", "delisted_firms"]])
    man_p = METADATA / "document_manifest.csv"
    if man_p.exists():
        m = pd.read_csv(man_p)
        rep.h2("Documents actually downloaded")
        rep.table(m.groupby(["statement_type", "period_type"]).agg(documents=("sha256", "nunique"),
                  firms=("ticker", "nunique"), first_year=("fiscal_year", "min"), last_year=("fiscal_year", "max"),
                  scanned_share=("has_text_layer", lambda s: float((s == False).mean()))).reset_index())  # noqa: E712
    lg = METADATA / "extraction_log.csv"
    if lg.exists():
        l = pd.read_csv(lg)
        rep.h2("Statement extraction")
        l["scope_label_vs_printed"] = (l["label_statement_type"] == l["scope_printed"]).map({True: "agree", False: "differ"})
        rep.table(l.groupby(["label_statement_type", "scope_printed"]).size().reset_index(name="documents"),
                  "Scope from CafeF label versus scope printed in the PDF.")
        for k in ("balancesheet", "incomestatement", "cashflow"):
            col = l[f"identities_{k}"].fillna("")
            n_pass, n_fail = col.str.count(":pass").sum(), col.str.count(":fail").sum()
            rep.p(f"{k}: arithmetic identities passed {n_pass}, failed {n_fail}.")
    x = PROCESSED / "extracted_financial_statements.parquet"
    if x.exists():
        e = pd.read_parquet(x)
        rep.table(e.groupby("extraction_confidence").size().reset_index(name="values"), "Extracted values by confidence.")
    rep.save(REPORTS / "free_source_capability_report.html")


if __name__ == "__main__":
    main()
