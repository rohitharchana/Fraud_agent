import networkx as nx
import itertools

class FraudPatternDetector:
    def __init__(self, graph):
        self.graph = graph

    def detect_circular_flows(self, max_length=5, max_cycles=500):
        print("Detecting circular money flows (bounded search)...")
        suspicious_cycles = []
        
        # Use an iterator with a hard cap to avoid hanging on dense graphs
        cycle_iter = nx.simple_cycles(self.graph)
        for cycle in itertools.islice(cycle_iter, max_cycles):
            if 2 < len(cycle) <= max_length:
                min_weight = float('inf')
                for i in range(len(cycle)):
                    u = cycle[i]
                    v = cycle[(i + 1) % len(cycle)]
                    weight = self.graph[u][v].get('weight', 0)
                    min_weight = min(min_weight, weight)

                if min_weight > 50000:
                    suspicious_cycles.append({
                        "cycle": cycle,
                        "bottleneck_amount": round(min_weight, 2)
                    })

        return suspicious_cycles

    def detect_shell_companies(self):
        print("Analyzing node centrality for shell company traits...")
        in_degree = dict(self.graph.in_degree(weight='weight'))
        out_degree = dict(self.graph.out_degree(weight='weight'))

        suspicious_shells = []
        for node in self.graph.nodes():
            in_vol = in_degree.get(node, 0)
            out_vol = out_degree.get(node, 0)

            if in_vol > 100000 and out_vol > 100000:
                ratio = min(in_vol, out_vol) / max(in_vol, out_vol)
                if ratio > 0.8:
                    suspicious_shells.append({
                        "node_id": node,
                        "in_volume": round(in_vol, 2),
                        "out_volume": round(out_vol, 2),
                        "pass_through_ratio": round(ratio, 4)
                    })

        return suspicious_shells
