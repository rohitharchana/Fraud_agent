import pandas as pd
import numpy as np
import uuid
import random
import os

def generate_synthetic_data(output_dir="data"):
    # Ensure data directory exists
    os.makedirs(output_dir, exist_ok=True)

    print("Generating synthetic datasets...")
    
    # 1. Businesses Dataset
    num_businesses = 100
    business_ids = [str(uuid.uuid4())[:8] for _ in range(num_businesses)]
    
    businesses = pd.DataFrame({
        "business_id": business_ids,
        "registration_date": pd.date_range(start="2020-01-01", periods=num_businesses, freq="W"),
        "industry_code": np.random.choice(["TECH", "TRADE", "IMPORT", "REAL", "CONSULTING"], num_businesses),
        "declared_revenue": np.random.uniform(50000, 5000000, num_businesses)
    })
    businesses.to_csv(f"{output_dir}/businesses.csv", index=False)
    
    # 2. Transactions Dataset
    num_transactions = 500
    
    # Normal transactions
    senders = np.random.choice(business_ids, num_transactions)
    receivers = np.random.choice(business_ids, num_transactions)
    
    # Create a Circular Flow (Fraud Pattern)
    # Loop: B1 -> B2 -> B3 -> B4 -> B1
    loop_size = 4
    loop_businesses = business_ids[:loop_size]
    
    loop_senders = []
    loop_receivers = []
    for i in range(loop_size):
        loop_senders.append(loop_businesses[i])
        loop_receivers.append(loop_businesses[(i + 1) % loop_size])
        
    senders = np.concatenate([senders, loop_senders * 5]) # repeat the loop multiple times
    receivers = np.concatenate([receivers, loop_receivers * 5])
    
    amounts = np.random.uniform(100, 50000, len(senders))
    
    # Inflate amounts for the circular loop to simulate money laundering/carousel fraud
    for i in range(len(amounts) - (loop_size * 5), len(amounts)):
        amounts[i] = np.random.uniform(200000, 500000)

    transactions = pd.DataFrame({
        "tx_id": [str(uuid.uuid4())[:12] for _ in range(len(senders))],
        "sender_id": senders,
        "receiver_id": receivers,
        "amount": amounts,
        "timestamp": pd.date_range(start="2023-01-01", periods=len(senders), freq="h")
    })
    
    # Remove self-loops
    transactions = transactions[transactions["sender_id"] != transactions["receiver_id"]]
    transactions.to_csv(f"{output_dir}/transactions.csv", index=False)
    
    print(f"Generated {len(businesses)} businesses and {len(transactions)} transactions with hidden circular patterns.")
    print(f"Data saved to {output_dir}/ directory.")
    
if __name__ == "__main__":
    generate_synthetic_data()
