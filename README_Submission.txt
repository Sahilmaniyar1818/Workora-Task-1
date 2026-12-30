WORKORA DATA ANALYTICS — TASK 1 SUBMISSION

Files:
- zephyrlink_customers_clean.csv: cleaned 4,000-row dataset
- Workora_Task1_Cleaning.ipynb: reproducible Python notebook
- clean_task1.py: Python script used by the notebook
- Workora_Task1_Cleaning_Log.pdf: completed cleaning log for submission
- Workora_Task1_Cleaning_Log.docx: editable cleaning log

Run instructions: place the raw CSV in the same folder as the notebook/script, update BASE to that folder if needed, then run the notebook from top to bottom. The script writes a new clean CSV and never modifies the raw CSV.

Review note: two monthly charges remain blank because the customer tenure is zero and a contract discount cannot be inferred safely. Missing non-zero-tenure totals remain blank. Two invalid churn-date records are marked ChurnDateInvalid=Yes for review.
