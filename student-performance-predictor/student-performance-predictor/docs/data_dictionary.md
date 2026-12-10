# Data dictionary

Source: UCI *Student Performance* dataset, Portuguese course file (`student-por.csv`,
649 rows) and Math course file (`student-mat.csv`, 395 rows), combined by
`src/data/load.py` into **1,044 rows**. Separator is `;`. The combined table has the
33 original columns plus three columns we create (`subject`, `student_id`, `fail`).

Grade scale: **0–20**, pass mark **10**. No missing values and no duplicate rows in
the raw files.

## The 33 original columns

### School and student

| Column | Meaning | Type | Range / values |
| --- | --- | --- | --- |
| `school` | Student's school | text | `GP` = Gabriel Pereira, `MS` = Mousinho da Silveira |
| `sex` | Student's sex | text | `F`, `M` |
| `age` | Age in years | number | 15–22 |
| `address` | Home address type | text | `U` = urban, `R` = rural |
| `famsize` | Family size | text | `LE3` = ≤ 3 people, `GT3` = > 3 people |
| `Pstatus` | Parents' cohabitation status | text | `T` = living together, `A` = apart |

### Family background

| Column | Meaning | Type | Range / values |
| --- | --- | --- | --- |
| `Medu` | Mother's education | number | 0 = none, 1 = primary (4th grade), 2 = 5th–9th, 3 = secondary, 4 = higher |
| `Fedu` | Father's education | number | 0 = none, 1 = primary (4th grade), 2 = 5th–9th, 3 = secondary, 4 = higher |
| `Mjob` | Mother's job | text | `teacher`, `health`, `services`, `at_home`, `other` |
| `Fjob` | Father's job | text | `teacher`, `health`, `services`, `at_home`, `other` |
| `reason` | Reason for choosing this school | text | `home`, `reputation`, `course`, `other` |
| `guardian` | Student's guardian | text | `mother`, `father`, `other` |

### Study habits and school life

| Column | Meaning | Type | Range / values |
| --- | --- | --- | --- |
| `traveltime` | Home-to-school travel time | number | 1 = < 15 min, 2 = 15–30 min, 3 = 30–60 min, 4 = > 60 min |
| `studytime` | Weekly study time | number | 1 = < 2 h, 2 = 2–5 h, 3 = 5–10 h, 4 = > 10 h |
| `failures` | Number of past class failures | number | 0–3 |
| `schoolsup` | Extra educational support from school | text | `yes`, `no` |
| `famsup` | Educational support from family | text | `yes`, `no` |
| `paid` | Extra paid classes in the course subject | text | `yes`, `no` |
| `activities` | Extra-curricular activities | text | `yes`, `no` |
| `nursery` | Attended nursery school | text | `yes`, `no` |
| `higher` | Wants to take higher education | text | `yes`, `no` |
| `internet` | Internet access at home | text | `yes`, `no` |
| `romantic` | In a romantic relationship | text | `yes`, `no` |

### Lifestyle and health

| Column | Meaning | Type | Range / values |
| --- | --- | --- | --- |
| `famrel` | Quality of family relationships | number | 1 = very bad … 5 = excellent |
| `freetime` | Free time after school | number | 1 = very low … 5 = very high |
| `goout` | Going out with friends | number | 1 = very low … 5 = very high |
| `Dalc` | Workday alcohol consumption | number | 1 = very low … 5 = very high |
| `Walc` | Weekend alcohol consumption | number | 1 = very low … 5 = very high |
| `health` | Current health status | number | 1 = very bad … 5 = very good |
| `absences` | Number of school absences | number | 0–75 observed (official range 0–93) |

### Grades

| Column | Meaning | Type | Range / values |
| --- | --- | --- | --- |
| `G1` | First-period grade | number | 0–20 |
| `G2` | Second-period grade | number | 0–20 |
| `G3` | Final grade (**target**) | number | 0–20 |

## Three columns we create (`src/data/load.py`)

| Column | Meaning | Type | Range / values |
| --- | --- | --- | --- |
| `subject` | Which course file the row came from | text | `portuguese`, `math` |
| `student_id` | Same person in both files gets the same id | number | 0–661 (662 students) |
| `fail` | Fail flag used as the pass/fail target | number | 1 when `G3 < 10`, else 0 |

`student_id` is built from the 13 columns in `src/config.py` `STUDENT_KEYS`
(school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason,
nursery, internet). It lets the split keep all of a student's rows on one side
(no leakage).

## Checks after loading

| Check | Value |
| --- | --- |
| Rows | 1,044 |
| Different students (`student_id`) | 662 |
| Failing rows (`fail = 1`) | 230 (22%) |
| Rows with `G3 = 0` | 53 (51 students) — the "left school" question in T05 |

G3 = 0 does not always mean a real grade of 0: it usually means the student left
school. The team decides in T05 whether to keep these rows (they count as fail) or
drop them from the grade model.
