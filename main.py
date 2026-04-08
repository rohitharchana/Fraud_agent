import json
from core.data_linkage import DataLinker
from core.graph_builder import GraphBuilder
from core.fraud_patterns import FraudPatternDetector
from core.anomaly_detection import AnomalyDetector
from core.risk_scorer import RiskScorer

def main():
    print("=== Fraud Detection AI Agent Validating Cross-Agency Data ===")
    
    # 1. Ingest & Link Data
    linker = DataLinker(data_dir="data")
    try:
        linked_data = linker.get_linked_data()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run `python generate_synthetic_data.py` first.")
        return

    # 2. Build Graph
    builder = GraphBuilder()
    graph = builder.build_from_data(linked_data)
    
    # 3. Detect Fraud Patterns
    pattern_detector = FraudPatternDetector(graph)
    suspicious_cycles = pattern_detector.detect_circular_flows()
    shell_companies = pattern_detector.detect_shell_companies()
    
    # 4. Anomaly Detection
    anomaly_detector = AnomalyDetector()
    anomalies = anomaly_detector.detect_transaction_anomalies(linked_data["transactions"])
    
    # 5. Risk Scoring
    scorer = RiskScorer()
    scorer.calculate_scores(suspicious_cycles, shell_companies, anomalies)
    high_risk_entities = scorer.get_high_risk_entities(threshold=75)
    
    # 6. Structured Output Report
    report = {
        "Summary": {
            "total_nodes_analyzed": graph.number_of_nodes(),
            "total_edges_analyzed": graph.number_of_edges(),
            "high_risk_entities_found": len(high_risk_entities)
        },
        "Detected_Fraud_Patterns": {
            "circular_flows_detected": len(suspicious_cycles),
            "potential_shell_hubs_detected": len(shell_companies)
        },
        "High_Risk_Entities": high_risk_entities,
        "Recommended_Actions": "Audit entities with risk score >= 85 immediately. Monitor entities with score 75-84."
    }
    
    print("\n=== FINAL INTELLIGENCE REPORT ===")
    print(json.dumps(report, indent=4))
    
    with open("intelligence_report.json", "w") as f:
        json.dump(report, f, indent=4)
    print("\nReport saved to intelligence_report.json")

if __name__ == "__main__":
    main()
