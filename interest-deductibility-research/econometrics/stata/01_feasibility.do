* Feasibility diagnostics only - NOT research results.
* Requires: reghdfe, ftools (ssc install reghdfe; ssc install ftools), coefplot (optional)
* Variable names may be shortened to 32 chars: see data/metadata/stata_name_map.json

version 17
clear all
set more off
cd "`c(pwd)'"
use "../../data/processed/research_panel_annual.dta", clear

* ---------------- panel structure
encode firm_id, gen(fid)
xtset fid fiscal_year
xtdescribe
duplicates report fid fiscal_year

* ---------------- main sample: non-financial firms
keep if sample_main == 1

* ---------------- descriptives
summarize investment leverage net_debt_issuance cash_holdings current_tax_burden ///
    cash_tax_burden current_etr cash_etr firm_size tangibility roa sales_growth tobins_q_proxy, detail
tabstat investment leverage cash_holdings current_tax_burden, by(fiscal_year) stat(mean p50 n)

* ---------------- exposure distribution (firm level, baseline-defined)
preserve
bysort fid: keep if _n == 1
summarize exposure_tightening_2017 exposure_relaxation_2020, detail
count if exposure_tightening_2017 > 0 & !missing(exposure_tightening_2017)
count if exposure_tightening_2017 == 0
count if missing(exposure_tightening_2017)
histogram exposure_tightening_2017 if exposure_tightening_2017 > 0, bin(40)
restore

* ---------------- baseline event study, 2017 tightening (ref. year 2016)
quietly summarize exposure_tightening_2017 if fiscal_year == 2016
gen expo17 = exposure_tightening_2017 / r(sd)
forvalues y = 2013/2022 {
    if `y' != 2016 {
        gen ev17_`y' = expo17 * (fiscal_year == `y')
    }
}
foreach yv in investment leverage cash_holdings current_tax_burden {
    reghdfe `yv' ev17_*, absorb(fid fiscal_year) vce(cluster fid)
    testparm ev17_2013 ev17_2014 ev17_2015
    reghdfe `yv' ev17_*, absorb(fid i.industry_id#i.fiscal_year) vce(cluster fid)
    testparm ev17_2013 ev17_2014 ev17_2015
}

* ---------------- continuous DID, 2013-2019
gen did17 = expo17 * post_2017
reghdfe investment did17 if inrange(fiscal_year, 2013, 2019), absorb(fid fiscal_year) vce(cluster fid)
reghdfe current_tax_burden did17 if inrange(fiscal_year, 2013, 2019), absorb(fid fiscal_year) vce(cluster fid)
