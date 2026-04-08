import pandas as pd
from sklearn.ensemble import IsolationForest
import numpy as np

class AnomalyDetector:
    def __init__(self, contamination=0.05):
        self.model = IsolationForest(contamination=contamination, random_state=42)
        
    def detect_transaction_anomalies(self, transactions_df):
        print("Detecting statistical anomalies in transactions...")
        
        # We need numerical features. For simplicity, let's aggregate by sender
        # to find senders with anomalous total amounts or tx counts.
        agg_df = transactions_df.groupby('sender_id').agg({
            'amount': ['sum', 'mean', 'count']
        }).reset_index()
        
        # Flatten multi-level columns
        agg_df.columns = ['sender_id', 'total_amount', 'avg_amount', 'tx_count']
        
        features = agg_df[['total_amount', 'avg_amount', 'tx_count']].fillna(0)
        
        # Fit Isolation Forest
        agg_df['anomaly_score'] = self.model.fit_predict(features)
        
        # IsolationForest returns -1 for outliners and 1 for inliers.
        anomalies = agg_df[agg_df['anomaly_score'] == -1]
        
        # Generate risk objects
        results = []
        for _, row in anomalies.iterrows():
            results.append({
                "node_id": row['sender_id'],
                "reason": "Statistical anomaly detected in transaction volume/frequency",
                "total_sent": row['total_amount']
            })
            
        return results
