# Key findings (T06)

What matters most for a student's final grade **G3**, taken from the charts in
`notebooks/01_data_study/`. Numbers are from the cleaned table (1,044 rows, 662
students, overall fail rate 22%). Correlation is a link, **not** a cause.

## The 10 factors that matter most

| # | Factor | Finding | Chart |
| --- | --- | --- | --- |
| 1 | **G2 (2nd-period grade)** | Strongest link to G3 (correlation **+0.911**). | `fig_correlation_heatmap.png` |
| 2 | **G1 (1st-period grade)** | Almost as strong (**+0.809**). Earlier grades predict the final grade best. | `fig_correlation_heatmap.png` |
| 3 | **Past failures** | Strongest *negative* link (**-0.383**). Median G3 drops 12 → 10 → 8 as failures go 0 → 1 → 2. | `fig_g3_by_studytime_failures.png` |
| 4 | **Wants higher education** | Biggest split by category: **51.7%** fail when `higher = no`, only **19.3%** when `yes`. | `fig_failrate_by_category.png` |
| 5 | **Subject** | Math fails **32.9%** vs Portuguese **15.4%** — about twice as often. | `fig_pass_fail_by_subject.png` |
| 6 | **School** | `MS` fails **31.2%** vs `GP` **18.8%**. | `fig_failrate_by_category.png` |
| 7 | **Mother's education (Medu)** | Positive link (**+0.201**); more education → higher G3. | `fig_correlation_heatmap.png` |
| 8 | **Study time** | Positive link (**+0.162**); median G3 rises 11 → 13 from study time 1 to 3. | `fig_g3_by_studytime_failures.png` |
| 9 | **Internet at home** | **26.7%** fail with no internet vs **20.8%** with it. | `fig_failrate_by_category.png` |
| 10 | **Mother's job (Mjob)** | Highest fail rate for `at_home` (**26.3%**), lowest for `health` (**15.9%**). | `fig_failrate_by_category.png` |

## Weaker links (seen but small)

- Father's education `Fedu` **+0.160**, daily/weekend alcohol `Dalc` **-0.130** /
  `Walc` **-0.116**, age **-0.125**, travel time **-0.103**, going out
  `goout` **-0.098**, health **-0.080**, free time **-0.065**.
- `sex` barely matters: male **23.2%** fail vs female **21.2%**.
- **Absences** is surprisingly weak as a straight-line link (**-0.046**); it is
  worth keeping as a feature because the model can use it in a non-linear way,
  but on its own it does not separate passing from failing students much.

## What this means for the models

- **With G1 and G2 available** (mid-term): the grade model can be very accurate,
  because G2 alone explains most of G3.
- **Without G1 and G2** (early warning, start of term): the models must lean on
  `failures`, `higher`, `Medu`/`Fedu`, `studytime`, `subject`, `school` and
  `internet`. Expect lower accuracy — that is the honest cost of warning early.
- Always use `subject`: math and Portuguese are clearly different populations.

## Note on the data

`G3 = 0` rows (53 rows, 51 students) are kept and count as a fail (decision in
`src/data/clean.py`, T05). They are most of the spike at grade 0 in the histogram
and the outliers at the bottom of the box plots.
