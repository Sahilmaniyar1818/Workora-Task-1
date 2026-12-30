import pandas as pd, numpy as np, re, json, os
from pathlib import Path
OUT=Path(__file__).parent
BASE=OUT/'workora-data-analytics-task-1' if (OUT/'workora-data-analytics-task-1'/'zephyrlink_customers_raw.csv').exists() else OUT
RAW=BASE/'zephyrlink_customers_raw.csv'
raw=pd.read_csv(RAW,dtype=str,keep_default_na=False)
df=raw.copy()
raw_rows=len(df); exact_dups=int(df.duplicated().sum()); df=df.drop_duplicates().copy()
# Standardise column names exactly as the data dictionary specifies.
rename={'Customer ID':'CustomerID','signup_date':'SignupDate','City ':'City','STATE':'State','gender':'Gender','Age Band':'AgeBand','plan':'Plan','Contract Type':'ContractType','payment_method':'PaymentMethod','Paperless Billing':'PaperlessBilling','Monthly Charges':'MonthlyChargeINR','TotalCharges':'TotalChargesINR','tenure (months)':'TenureMonths','Support Tickets (90d)':'SupportTickets90d','Avg Monthly Data GB':'AvgMonthlyDataGB','Streaming Add-on':'StreamingAddOn','Churn':'Churned','Churn Date':'ChurnDate'}
df=df.rename(columns=rename)
for c in df.columns: df[c]=df[c].astype(str).str.strip()
# Dates: source uses ISO, day-first slash/dash, and English month names.
def parse_date(x):
    x=str(x).strip()
    if not x: return pd.NaT
    for fmt in ('%Y-%m-%d','%d/%m/%Y','%d-%m-%Y','%b %d, %Y','%B %d, %Y'):
        z=pd.to_datetime(x,format=fmt,errors='coerce')
        if pd.notna(z): return z
    return pd.NaT
for c in ['SignupDate','ChurnDate']: df[c]=df[c].apply(parse_date)
# Numeric cleaning
def num(s):
    t=s.astype(str).str.replace(r'(?i)\b(?:rs\.?|inr)\s*','',regex=True).str.replace(',','',regex=False).str.strip()
    return pd.to_numeric(t,errors='coerce')
for c in ['MonthlyChargeINR','TotalChargesINR','TenureMonths','SupportTickets90d','AvgMonthlyDataGB']:
    df[c]=num(df[c])
# Categories
city_map={'Bangalore':'Bengaluru','Calcutta':'Kolkata','Gurgaon':'Gurugram','Cochin':'Kochi','Mangalore':'Mangaluru','Mysore':'Mysuru','Trivandrum':'Thiruvananthapuram','Vizag':'Visakhapatnam'}
df['City']=df['City'].str.strip().str.title().replace(city_map)
state_map={'MH':'Maharashtra','GJ':'Gujarat','KA':'Karnataka','TN':'Tamil Nadu','DL':'Delhi','WB':'West Bengal','TS':'Telangana','UP':'Uttar Pradesh','KL':'Kerala','HR':'Haryana'}
df['State']=df['State'].replace(state_map)
df['Gender']=df['Gender'].str.upper().map({'M':'Male','MALE':'Male','F':'Female','FEMALE':'Female'})
df['ContractType']=df['ContractType'].str.lower().map({'month-to-month':'Month-to-month','month to month':'Month-to-month','monthly':'Month-to-month','one year':'One year','1 year':'One year','two year':'Two year','2 yr':'Two year'})
df['PaymentMethod']=df['PaymentMethod'].str.lower().map({'upi autopay':'UPI AutoPay','credit card':'Credit card','net banking':'Net banking','netbanking':'Net banking','cash at store':'Cash at store','cash':'Cash at store'})
for c in ['PaperlessBilling','StreamingAddOn']:
    df[c]=df[c].str.lower().map({'yes':'Yes','y':'Yes','no':'No','n':'No'})
df['Churned']=df['Churned'].str.lower().map({'yes':'Yes','1':'Yes','no':'No','0':'No'})
# resolve duplicate CustomerIDs using the row with the strongest date/tenure consistency and completeness.
ref=pd.Timestamp('2026-11-30')
def tenure_expected(r):
    if pd.isna(r['SignupDate']): return np.nan
    end=r['ChurnDate'] if r['Churned']=='Yes' and pd.notna(r['ChurnDate']) else ref
    if pd.isna(end): return np.nan
    return (end.year-r['SignupDate'].year)*12+(end.month-r['SignupDate'].month)-int(end.day<r['SignupDate'].day)
def score(r):
    expected=tenure_expected(r)
    t=r['TenureMonths']
    consistency=abs(t-expected) if pd.notna(t) and pd.notna(expected) else 999
    complete=r.notna().sum()
    return (consistency, -complete)
df['_score']=df.apply(score,axis=1)
conflict_ids=int(df.loc[df.CustomerID.duplicated(keep=False),'CustomerID'].nunique())
df=df.sort_values(['CustomerID','_score']).drop_duplicates('CustomerID',keep='first').drop(columns='_score').copy()
# Fix invalid tenure only when signup/churn dates provide a deterministic replacement.
exp=df.apply(tenure_expected,axis=1)
bad_tenure=df['TenureMonths'].notna() & ~df['TenureMonths'].between(0,47)
fix_tenure=bad_tenure & exp.notna() & exp.between(0,47)
df.loc[fix_tenure,'TenureMonths']=exp[fix_tenure]
df.loc[bad_tenure & ~fix_tenure,'TenureMonths']=np.nan
# Enforce numeric ranges; impossible values become blank, not guessed.
for c,lo,hi in [('SupportTickets90d',0,10),('AvgMonthlyDataGB',8,1400)]:
    df.loc[df[c].notna() & ~df[c].between(lo,hi),c]=np.nan
# Validate charge amount against the plan/contract/streaming price list.
prices={'Basic 40':499,'Standard 100':699,'Standard 150 + OTT':899,'Premium 300':1099,'Premium 500 + OTT':1399,'Ultra 1 Gbps':1999}
# Fix obvious 100x money-entry errors (e.g. 89900 -> 899) only if divided by 100 lands on a valid price.
monthly_before=df['MonthlyChargeINR'].copy()
valid_charges=set()
for _,r in df.iterrows():
    if r['Plan'] in prices and r['ContractType'] in ['Month-to-month','One year','Two year'] and r['StreamingAddOn'] in ['Yes','No']:
        base=prices[r['Plan']]; extra=149 if r['StreamingAddOn']=='Yes' and 'OTT' not in r['Plan'] else 0
        disc=0 if r['ContractType']=='Month-to-month' else (50 if r['ContractType']=='One year' else 100)
        valid_charges.add(base-disc+extra)
valid_charges |= set(prices.values())
scaled=(df['MonthlyChargeINR']>2148)&((df['MonthlyChargeINR']/100).round(2).isin(valid_charges))
df.loc[scaled,'MonthlyChargeINR']=df.loc[scaled,'MonthlyChargeINR']/100
# Derive expected monthly charge candidates using plan pricing.
def charge_candidates(r):
    if r['Plan'] not in prices: return []
    extra=149 if r['StreamingAddOn']=='Yes' and 'OTT' not in r['Plan'] else 0
    offs=[0] if r['ContractType']=='Month-to-month' else ([50,100] if r['ContractType'] in ['One year','Two year'] else [0,50,100])
    return sorted(set(prices[r['Plan']]-o+extra for o in offs))
# fill missing monthly charge from known total / tenure if candidate supports estimate; otherwise use plan candidate and flag.
df['MonthlyChargeFilled']='No'
for i,r in df[df['MonthlyChargeINR'].isna()].iterrows():
    cand=charge_candidates(r)
    if pd.notna(r['TotalChargesINR']) and pd.notna(r['TenureMonths']) and r['TenureMonths']>0 and cand:
        estimate=r['TotalChargesINR']/r['TenureMonths']
        chosen=next((p for p in cand if p>=estimate-0.5),cand[-1])
        df.at[i,'MonthlyChargeINR']=chosen; df.at[i,'MonthlyChargeFilled']='Yes'
    elif r['TenureMonths']==0 and r['ContractType']=='Month-to-month' and cand:
        df.at[i,'MonthlyChargeINR']=cand[0]; df.at[i,'MonthlyChargeFilled']='Yes'
# set expected total charges to zero for new customers; keep other unknown totals blank.
df['TotalChargesFilled']='No'
mask=(df['TenureMonths']==0)&df['TotalChargesINR'].isna()
df.loc[mask,'TotalChargesINR']=0; df.loc[mask,'TotalChargesFilled']='Yes'
# Churn/date logic: blank churn date for active accounts; invalid date relations become blank and are flagged.
df['ChurnDateInvalid']='No'
invalid_churn=(df['Churned']=='No')&df['ChurnDate'].notna()
df.loc[invalid_churn,'ChurnDateInvalid']='Yes'; df.loc[invalid_churn,'ChurnDate']=pd.NaT
invalid_churn2=(df['Churned']=='Yes') & (df['ChurnDate'].isna() | (df['ChurnDate']<df['SignupDate']) | (df['ChurnDate']>ref))
df.loc[invalid_churn2,'ChurnDateInvalid']='Yes'; df.loc[invalid_churn2,'ChurnDate']=pd.NaT
# Tenure/charge sanity: impossible range values become blank; keep totals if plausible, flag large mismatch.
# Convert dates to ISO strings.
for c in ['SignupDate','ChurnDate']:
    df[c]=pd.to_datetime(df[c],errors='coerce').dt.strftime('%Y-%m-%d').fillna('')
# Column order + numeric types as plain numbers.
cols=['CustomerID','SignupDate','City','State','Gender','AgeBand','Plan','ContractType','PaymentMethod','PaperlessBilling','MonthlyChargeINR','TotalChargesINR','TenureMonths','SupportTickets90d','AvgMonthlyDataGB','StreamingAddOn','Churned','ChurnDate','MonthlyChargeFilled','TotalChargesFilled','ChurnDateInvalid']
for c in ['MonthlyChargeINR','TotalChargesINR','TenureMonths','SupportTickets90d','AvgMonthlyDataGB']:
    df[c]=pd.to_numeric(df[c],errors='coerce')
# Round money and data to sensible precision; preserve numeric columns.
df['MonthlyChargeINR']=df['MonthlyChargeINR'].round(2); df['TotalChargesINR']=df['TotalChargesINR'].round(2); df['AvgMonthlyDataGB']=df['AvgMonthlyDataGB'].round(1)
df=df[cols].sort_values('CustomerID').reset_index(drop=True)
clean_path=OUT/'zephyrlink_customers_clean.csv'; df.to_csv(clean_path,index=False)
# diagnostics json
stats={'raw_rows':raw_rows,'exact_duplicates_removed':exact_dups,'unique_ids_before_conflict_resolution':int(raw.drop_duplicates()['Customer ID'].nunique()),'conflicting_customer_ids':conflict_ids,'rows_after_deduplication':len(df),'gender_blank':int(df.Gender.isna().sum()),'ageband_blank':int(df.AgeBand.eq('').sum()),'support_blank':int(df.SupportTickets90d.isna().sum()),'monthly_charge_filled':int(df.MonthlyChargeFilled.eq('Yes').sum()),'total_charge_zero_filled':int(df.TotalChargesFilled.eq('Yes').sum()),'invalid_churn_dates_flagged':int(df.ChurnDateInvalid.eq('Yes').sum()),'monthly_out_of_range':int((df.MonthlyChargeINR.notna() & ~df.MonthlyChargeINR.between(399,2148)).sum()),'tenure_out_of_range':int((df.TenureMonths.notna() & ~df.TenureMonths.between(0,47)).sum()),'customerid_duplicates_final':int(df.CustomerID.duplicated().sum()),'missing':{c:int(df[c].isna().sum()+df[c].astype(str).eq('').sum()) for c in cols}}
(OUT/'cleaning_stats.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
