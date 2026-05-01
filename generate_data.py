"""
generate_data.py
Generates a synthetic e-commerce transaction dataset that mirrors
realistic Indian payment behaviour — UPI growth, regional variance,
weekend spikes, and failure patterns.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

NUM_RECORDS = 52_000

PAYMENT_METHODS = ['UPI', 'Credit Card', 'Debit Card', 'Net Banking', 'Wallet']

# UPI market share grew from ~28% to ~46% over the year
# Other methods decline proportionally
REGIONS = {
    'Maharashtra':    {'UPI': 0.42, 'Credit Card': 0.22, 'Debit Card': 0.18, 'Net Banking': 0.10, 'Wallet': 0.08},
    'Karnataka':      {'UPI': 0.48, 'Credit Card': 0.20, 'Debit Card': 0.16, 'Net Banking': 0.09, 'Wallet': 0.07},
    'Tamil Nadu':     {'UPI': 0.44, 'Credit Card': 0.19, 'Debit Card': 0.18, 'Net Banking': 0.11, 'Wallet': 0.08},
    'Delhi':          {'UPI': 0.39, 'Credit Card': 0.25, 'Debit Card': 0.17, 'Net Banking': 0.12, 'Wallet': 0.07},
    'Uttar Pradesh':  {'UPI': 0.50, 'Credit Card': 0.12, 'Debit Card': 0.22, 'Net Banking': 0.09, 'Wallet': 0.07},
    'Gujarat':        {'UPI': 0.45, 'Credit Card': 0.20, 'Debit Card': 0.17, 'Net Banking': 0.10, 'Wallet': 0.08},
    'West Bengal':    {'UPI': 0.40, 'Credit Card': 0.18, 'Debit Card': 0.21, 'Net Banking': 0.12, 'Wallet': 0.09},
    'Rajasthan':      {'UPI': 0.46, 'Credit Card': 0.15, 'Debit Card': 0.22, 'Net Banking': 0.10, 'Wallet': 0.07},
    'Telangana':      {'UPI': 0.51, 'Credit Card': 0.18, 'Debit Card': 0.15, 'Net Banking': 0.09, 'Wallet': 0.07},
    'Punjab':         {'UPI': 0.43, 'Credit Card': 0.17, 'Debit Card': 0.20, 'Net Banking': 0.11, 'Wallet': 0.09},
}

DEVICE_TYPES = ['Mobile', 'Desktop', 'Tablet']
DEVICE_WEIGHTS = [0.68, 0.25, 0.07]

# Success rates by payment method (realistic)
SUCCESS_RATES = {
    'UPI':         0.91,
    'Credit Card': 0.87,
    'Debit Card':  0.83,
    'Net Banking': 0.79,
    'Wallet':      0.93,
}

START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2023, 12, 31, 23, 59, 59)

def random_timestamp(start, end):
    delta = end - start
    total_seconds = int(delta.total_seconds())
    rand_seconds = random.randint(0, total_seconds)
    ts = start + timedelta(seconds=rand_seconds)

    # Evening peak: 18-22h gets 2x weight — re-roll 30% of timestamps
    if random.random() < 0.30:
        hour_weights = [1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,3,3,3,3,2,1]
        hour = random.choices(range(24), weights=hour_weights)[0]
        ts = ts.replace(hour=hour, minute=random.randint(0,59), second=random.randint(0,59))
    return ts


def simulate_upi_growth(timestamp):
    """UPI share grows linearly across the year from 35% to 52%."""
    day_of_year = timestamp.timetuple().tm_yday
    return 0.35 + (day_of_year / 365) * 0.17


rows = []
for i in range(NUM_RECORDS):
    ts = random_timestamp(START_DATE, END_DATE)
    region = random.choice(list(REGIONS.keys()))
    weights = list(REGIONS[region].values())

    # Adjust UPI weight dynamically based on timestamp
    upi_share = simulate_upi_growth(ts)
    adjusted = weights.copy()
    original_upi = weights[0]
    delta = upi_share - original_upi
    adjusted[0] = upi_share
    # Distribute delta reduction across other methods proportionally
    others_sum = sum(weights[1:])
    for j in range(1, len(adjusted)):
        adjusted[j] = max(0.01, weights[j] - delta * (weights[j] / others_sum))

    method = random.choices(PAYMENT_METHODS, weights=adjusted)[0]

    # Weekend boost for UPI
    if ts.weekday() >= 5 and method == 'UPI':
        success_rate = min(SUCCESS_RATES['UPI'] + 0.02, 0.97)
    else:
        success_rate = SUCCESS_RATES[method]

    rand = random.random()
    if rand < success_rate:
        status = 'success'
    elif rand < success_rate + 0.06:
        status = 'failed'
    else:
        status = 'abandoned'

    amount = round(np.random.lognormal(mean=6.5, sigma=1.1), 2)
    if status == 'abandoned':
        amount = 0.0

    device = random.choices(DEVICE_TYPES, weights=DEVICE_WEIGHTS)[0]

    rows.append({
        'transaction_id': f'TXN{1000000 + i}',
        'user_id':        f'USR{random.randint(10000, 99999)}',
        'amount':          amount,
        'payment_method':  method,
        'status':          status,
        'region':          region,
        'timestamp':       ts.strftime('%Y-%m-%d %H:%M:%S'),
        'device_type':     device,
    })

df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
df.to_csv('transactions.csv', index=False)
print(f"Dataset generated: {len(df):,} records")
print(df['payment_method'].value_counts())
print(df['status'].value_counts())