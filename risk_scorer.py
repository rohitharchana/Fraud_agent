class RiskScorer:
    def __init__(self):
        self.scores = {}
        
    def _add_score(self, node_id, points, reason):
        if node_id not in self.scores:
            self.scores[node_id] = {"score": 0, "reasons": []}
        
        self.scores[node_id]["score"] += points
        self.scores[node_id]["reasons"].append(reason)
        # Cap at 100
        self.scores[node_id]["score"] = min(self.scores[node_id]["score"], 100)

    def calculate_scores(self, cycles, shells, anomalies):
        print("Calculating composite risk scores...")
        
        # Circular flow nodes get major penalty
        for cycle_data in cycles:
            penalty = 40
            if cycle_data['bottleneck_amount'] > 100000:
                penalty = 60
            for node in cycle_data['cycle']:
                self._add_score(node, penalty, f"Part of suspicious circular flow (bottleneck {cycle_data['bottleneck_amount']:.2f})")
                
        # Pass-through shells penalty
        for shell in shells:
            self._add_score(shell['node_id'], 50, "Hub characteristics indicating pass-through shell company")
            
        # Statistical anomalies penalty
        for anomaly in anomalies:
            self._add_score(anomaly['node_id'], 30, anomaly['reason'])
            
        return self.scores
        
    def get_high_risk_entities(self, threshold=70):
        high_risk = {k: v for k, v in self.scores.items() if v['score'] >= threshold}
        # Sort by score descending
        return dict(sorted(high_risk.items(), key=lambda item: item[1]['score'], reverse=True))
