import pandas as pd
import os

class DataLinker:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        
    def load_businesses(self):
        filepath = os.path.join(self.data_dir, "businesses.csv")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing {filepath}")
            
        print("Loading businesses dataset...")
        df = pd.read_csv(filepath)
        return df
        
    def load_transactions(self):
        filepath = os.path.join(self.data_dir, "transactions.csv")
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Missing {filepath}")
            
        print("Loading transactions dataset...")
        df = pd.read_csv(filepath)
        return df

    def get_linked_data(self):
        """
        Loads and optionally cleans/links datasets.
        In a real scenario, this matches cross-agency schemas.
        """
        businesses = self.load_businesses()
        transactions = self.load_transactions()
        
        return {
            "businesses": businesses,
            "transactions": transactions
        }
