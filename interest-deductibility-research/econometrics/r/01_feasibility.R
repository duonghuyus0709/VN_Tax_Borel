# Feasibility diagnostics only - NOT research results.
# install.packages(c("arrow", "fixest", "data.table"))
suppressPackageStartupMessages({library(arrow); library(fixest); library(data.table)})

p <- as.data.table(read_parquet("../../data/processed/research_panel_annual.parquet"))

# ---- panel structure
stopifnot(!anyDuplicated(p[, .(firm_id, fiscal_year)]))
print(p[, .N, by = fiscal_year][order(fiscal_year)])

d <- p[sample_main == 1]

# ---- descriptives
vars <- c("investment", "leverage", "net_debt_issuance", "cash_holdings", "current_tax_burden",
          "cash_tax_burden", "current_etr", "cash_etr", "firm_size", "tangibility", "roa", "sales_growth")
vars <- intersect(vars, names(d))
print(d[, lapply(.SD, function(x) c(mean = mean(x, na.rm = TRUE), n = sum(!is.na(x)))), .SDcols = vars])

# ---- exposure distribution
f <- unique(d, by = "firm_id")
print(summary(f$exposure_tightening_2017))
print(table(cut(f$interest_to_ebitda_2016, c(-Inf, 0.2, 0.3, Inf)), useNA = "ifany"))

# ---- baseline event study, 2017 tightening, ref 2016
d[, expo17 := exposure_tightening_2017 / sd(f$exposure_tightening_2017, na.rm = TRUE)]
es1 <- feols(investment ~ i(fiscal_year, expo17, ref = 2016) | firm_id + fiscal_year,
             data = d, cluster = ~firm_id)
es2 <- feols(investment ~ i(fiscal_year, expo17, ref = 2016) | firm_id + industry_id^fiscal_year,
             data = d, cluster = ~firm_id)
etable(es1, es2)
iplot(es1, main = "Feasibility diagnostic: investment x exposure (1 SD)")
for (y in c("leverage", "cash_holdings", "current_tax_burden")) {
  m <- feols(as.formula(paste(y, "~ i(fiscal_year, expo17, ref = 2016) | firm_id + fiscal_year")),
             data = d, cluster = ~firm_id)
  print(wald(m, keep = "2013|2014|2015"))
}
