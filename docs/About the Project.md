# Student Dropout and Academic Success Prediction

# Classification Task

Artificial Intelligence – Team Project

## About the Dataset

Higher education institutions lose many students before they graduate. Dropout and academic failure hurt the students and the institution, and the earlier a student at risk is identified, the more can be done to help. This dataset comes from a higher education institution in Portugal. Each row is one student enrolled in an undergraduate degree (for example agronomy, design, education, nursing, journalism, management, social service or technologies).

For every student you are given:

- **Information known at enrollment:** academic path, demographics and socio-economic factors.
- **Academic performance:** curricular units and grades at the end of the 1st and 2nd semesters.
- **Macroeconomic indicators:** unemployment rate, inflation rate and GDP.

Your goal is to predict the student's final status (Target) from this information.

**Use case.** An early-warning system. After the second semester, a university could run your model to flag students who are likely to drop out and offer tutoring, counselling or financial support before it is too late. Students predicted as _Enrolled_ (still studying after the normal duration of the course) can be helped to finish. A good model also shows which factors matter most for student success.

## Classes to Predict (Target)

The task is a **three-class classification** problem. All three statuses describe the student at the end of the normal duration of the course.

| Class      | Meaning                                                               | Share of train.csv     |
| ---------- | --------------------------------------------------------------------- | ---------------------- |
| `Graduate` | The student completed the degree.                                     | 49.9% (1,767 students) |
| ---        | ---                                                                   | ---                    |
| `Dropout`  | The student left without completing the degree.                       | 32.1% (1,137 students) |
| ---        | ---                                                                   | ---                    |
| `Enrolled` | The student is still enrolled: has neither graduated nor dropped out. | 17.9% (635 students)   |
| ---        | ---                                                                   | ---                    |

The classes are **imbalanced**

Train and Test Data

| File        | Rows  | Columns                        | What it contains                                                                                                        |
| ----------- | ----- | ------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `train.csv` | 3,539 | 38 (id + 36 features + Target) | Labelled students. Use it to explore, clean, train, validate and tune your models.                                      |
| ---         | ---   | ---                            | ---                                                                                                                     |
| `test.csv`  | 885   | 37 (id + 36 features)          | Unlabelled students (Target is hidden). Provided for the Kaggle competition, which is described in a separate document. |
| ---         | ---   | ---                            | ---                                                                                                                     |

- test.csv has no labels, so you cannot measure accuracy on it. All students evaluate their models on the validation and test parts of their own split of train.csv (see requirement 5).

## Column Dictionary

There are 36 features plus id and Target. Columns marked _code_ are **categories stored as numbers** (for example Course = 9500 is a degree program, not a quantity): treat them as nominal variables.

### Identifier and target

| Column   | Type       | Description                                                                                            | Values                      |
| -------- | ---------- | ------------------------------------------------------------------------------------------------------ | --------------------------- |
| `id`     | Identifier | Random unique id of the row. Not a feature: drop it before modelling and use it only to identify rows. | Integer                     |
| ---      | ---        | ---                                                                                                    | ---                         |
| `Target` | Label      | Final status of the student. Only in train.csv.                                                        | Graduate, Dropout, Enrolled |
| ---      | ---        | ---                                                                                                    | ---                         |

### Demographic

| Column              | Type         | Description                                      | Values                                                                                          |
| ------------------- | ------------ | ------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| `Marital status`    | Nominal code | Marital status of the student.                   | 1 single, 2 married, 3 widower, 4 divorced, 5 facto union (de facto union), 6 legally separated |
| ---                 | ---          | ---                                              | ---                                                                                             |
| `Nacionality`       | Nominal code | Nationality of the student.                      | Appendix A.4                                                                                    |
| ---                 | ---          | ---                                              | ---                                                                                             |
| `Gender`            | Binary       | Gender of the student.                           | 1 male, 0 female                                                                                |
| ---                 | ---          | ---                                              | ---                                                                                             |
| `Age at enrollment` | Integer      | Age of the student, in years, at enrollment.     | Whole years                                                                                     |
| ---                 | ---          | ---                                              | ---                                                                                             |
| `International`     | Binary       | Whether the student is an international student. | 1 yes, 0 no                                                                                     |
| ---                 | ---          | ---                                              | ---                                                                                             |
| `Displaced`         | Binary       | Whether the student is a displaced person.       | 1 yes, 0 no                                                                                     |
| ---                 | ---          | ---                                              | ---                                                                                             |

### Socio-economic

| Column                      | Type         | Description                                              |
| --------------------------- | ------------ | -------------------------------------------------------- |
| `Mother's qualification`    | Nominal code | Education level (qualification) of the student's mother. |
| ---                         | ---          | ---                                                      |
| `Father's qualification`    | Nominal code | Education level (qualification) of the student's father. |
| ---                         | ---          | ---                                                      |
| `Mother's occupation`       | Nominal code | Occupation of the student's mother.                      |
| ---                         | ---          | ---                                                      |
| `Father's occupation`       | Nominal code | Occupation of the student's father.                      |
| ---                         | ---          | ---                                                      |
| `Educational special needs` | Binary       | Whether the student has special educational needs.       |
| ---                         | ---          | ---                                                      |
| `Debtor`                    | Binary       | Whether the student is a debtor.                         |
| ---                         | ---          | ---                                                      |
| `Tuition fees up to date`   | Binary       | Whether the student's tuition fees are paid up to date.  |
| ---                         | ---          | ---                                                      |
| `Scholarship holder`        | Binary       | Whether the student holds a scholarship.                 |
| ---                         | ---          | ---                                                      |

### Academic path at enrollment

| Column                           | Type            | Description                                                                     |
| -------------------------------- | --------------- | ------------------------------------------------------------------------------- |
| `Application mode`               | Nominal code    | The way the student applied for admission (application phase or special route). |
| ---                              | ---             | ---                                                                             |
| `Application order`              | Ordinal integer | Order of choice in which the student applied for this course.                   |
| ---                              | ---             | ---                                                                             |
| `Course`                         | Nominal code    | The degree program the student is enrolled in.                                  |
| ---                              | ---             | ---                                                                             |
| `Daytime/evening attendance`     | Binary          | Whether the student attends classes during the day or in the evening.           |
| ---                              | ---             | ---                                                                             |
| `Previous qualification`         | Nominal code    | Qualification the student obtained before entering higher education.            |
| ---                              | ---             | ---                                                                             |
| `Previous qualification (grade)` | Numeric         | Grade of the previous qualification.                                            |
| ---                              | ---             | ---                                                                             |
| `Admission grade`                | Numeric         | Admission grade of the student.                                                 |
| ---                              | ---             | ---                                                                             |

### Academic performance in the 1st and 2nd semesters

Each measure exists twice, once for the 1st semester and once for the 2nd (for example Curricular units 1st sem (credited) and Curricular units 2nd sem (credited)). A curricular unit is one subject of the degree.

| Column (per semester)                                | Type          | Description                                                              |
| ---------------------------------------------------- | ------------- | ------------------------------------------------------------------------ |
| `Curricular units 1st/2nd sem (credited)`            | Integer count | Number of curricular units credited.                                     |
| ---                                                  | ---           | ---                                                                      |
| `Curricular units 1st/2nd sem (enrolled)`            | Integer count | Number of curricular units the student enrolled in.                      |
| ---                                                  | ---           | ---                                                                      |
| `Curricular units 1st/2nd sem (evaluations)`         | Integer count | Number of evaluations (exams and other assessments) of curricular units. |
| ---                                                  | ---           | ---                                                                      |
| `Curricular units 1st/2nd sem (approved)`            | Integer count | Number of curricular units approved (passed).                            |
| ---                                                  | ---           | ---                                                                      |
| `Curricular units 1st/2nd sem (grade)`               | Numeric       | Grade average in the semester.                                           |
| ---                                                  | ---           | ---                                                                      |
| `Curricular units 1st/2nd sem (without evaluations)` | Integer count | Number of curricular units without evaluations.                          |
| ---                                                  | ---           | ---                                                                      |

In this data a grade average of 0 is a genuine value: it appears only for students with no approved units in that semester.

### Macroeconomic indicators

| Column              | Type    | Description                 |
| ------------------- | ------- | --------------------------- |
| `Unemployment rate` | Numeric | Unemployment rate (%).      |
| ---                 | ---     | ---                         |
| `Inflation rate`    | Numeric | Inflation rate (%).         |
| ---                 | ---     | ---                         |
| `GDP`               | Numeric | GDP indicator, as provided. |
| ---                 | ---     | ---                         |

These three columns take only about ten different values in the whole dataset, so they behave like a period indicator rather than a per-student measure. Negative values are normal for Inflation rate and GDP.

Use the valid ranges above (grades, counts, scales) when you look for garbage values.

## Deliverables

- A Python file with your complete implemented pipeline.
- A report explaining in detail your work.

Taking part in the Kaggle competition. It is described in the separate **Kaggle Competition** document.

## Rules

### General rules

- Don't share code outside of the team. Any detected plagiarism for any portion of the code will be considered as 0 for the whole project mark.
- Don't use external data.

**Project Requirements**

**1\. Report:** Students report their final work via a report that explains every step implemented. For example: _We approached the problem with the assumption that features A, B and C affect the response variable the most ..._

**2\. Data exploration and statistical analysis (Phase 1):** Before applying any preprocessing technique, explore the data first, apply sanity checks and decide which preprocessing techniques you need for data cleaning. Apply EDA on train.csv (you can also compare it with test.csv) and check the ranges against the column dictionary.

**3\. Preprocessing (Phase 1):** Before building your models, make sure the dataset is clean and ready to use. Decide what you need to do about the data:

- Check for null values
- Apply feature engineering
- Drop unnecessary columns (for example id)
- Check for class imbalance
- Check for garbage values (impossible values or values outside the valid range)
- Check for duplicates
- Label encoding (the Target and the categorical code columns)
- Feature scaling

Note that these steps are not ordered. You should search for problems in the data and solve these issues in a logical order. Anything you learn from the training data (imputation values, encoders, scalers) must be applied in the same way to the validation and test data.

**4\. Feature selection:** Apply a Genetic Algorithm to select the most important features for your model. Use it to choose the best features for the decision tree model; the same features can be used for the other models.

**5\. Splitting data (train / validation / test):** Split train.csv into 70% train, 15% validation and 15% test. When applying feature selection with a genetic algorithm, the fitness function is the accuracy of the model's validation data.

**6\. Model selection and training:** You **MUST** train these classification models: KNN, Decision Trees and MLP.

**7\. Hyper-parameter tuning:** Apply grid search or random search.

**8\. Model evaluation:** When you get the best parameters for each classifier, use the accuracy metric to evaluate every hyper-parameter-tuned classifier. Mention which classifier gave the best performance.

## Project Phases

**Phase 1: Data analysis and preprocessing.** Phase 1 of the project **discussion is scheduled for the final week of the semester during regular lecture hours**. A detailed schedule will be sent to you at a later date.

Phase 1 covers requirements 2 (data exploration and statistical analysis) and 3 (preprocessing).

**Phase 2: Final Discussion**

Phase 2 covers the rest of the project requirements and your complete work. Be ready to explain and justify what you did in each part.

**1\. Feature selection (requirement 4):**

**2\. Data splitting (requirement 5):**

**3\. Model selection and training (requirement 6):**

**4\. Hyper-parameter tuning (requirement 7):**

**5\. Model evaluation (requirement 8):**

- Report the accuracy of every tuned classifier.
- Compare the classifiers and state which one performed best.

**6\. Complete pipeline and report (requirement 1):**

- Your Python file must run the full pipeline end to end: preprocessing, feature selection, training, tuning and evaluation.
- Your report must explain every step in detail, including the assumptions behind your choices.

**Deliverables:** the Python file and the report, submitted in the _Project Submission_ on Moodle before the project deadline.

## Project Deadline

**20 DEC 2026 11:30 PM**

Deliver your work in the _Project Submission_ on Moodle.