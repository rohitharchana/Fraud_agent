import networkx as nx

class GraphBuilder:
    def __init__(self):
        self.G = nx.DiGraph()
        
    def build_from_data(self, linked_data):
        print("Building complex network graph from data...")
        businesses_df = linked_data["businesses"]
        transactions_df = linked_data["transactions"]
        
        # Add nodes
        for _, row in businesses_df.iterrows():
            # Only storing necessary metadata, ID is anonymized hash
            self.G.add_node(
                row['business_id'],
                industry=row['industry_code'],
                declared_revenue=row['declared_revenue'],
                type="business"
            )
            
        # Add edges (Financial flow)
        for _, row in transactions_df.iterrows():
            sender = row['sender_id']
            receiver = row['receiver_id']
            amount = row['amount']
            
            # If edge exists, add amount to weight
            if self.G.has_edge(sender, receiver):
                self.G[sender][receiver]['weight'] += amount
                self.G[sender][receiver]['tx_count'] += 1
            else:
                self.G.add_edge(sender, receiver, weight=amount, tx_count=1)
                
        print(f"Graph constructed: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges.")
        return self.G
