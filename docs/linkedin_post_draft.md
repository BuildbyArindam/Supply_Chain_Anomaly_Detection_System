# LinkedIn post draft

*(about 250 words; add a dashboard screenshot or a short screen recording as the first image)*

---

A cold room drifts two degrees over an afternoon. A truck leaves its route. Forty units vanish from a stock count. Easy to spot afterwards, hard to catch while it is happening.

I just finished a 30-day build of a real-time anomaly detection system for supply chains: simulated warehouse, GPS and inventory streams, scored live through Kafka by an ensemble of four models, with a dashboard and feedback loop on top.

Three things I'm proud of:

1. **The ensemble earns its keep.** A statistical detector, an Isolation Forest and two LSTMs, stacked with LightGBM. On a held-out day the stack reached F1 0.644 with a 0.2% false-positive rate, against 0.576 for the best single model.

2. **The feedback loop closes.** When an analyst marks an alert as a false positive, that sensor's threshold adjusts immediately. A drift detector watches the verdicts and can trigger retraining, and a challenger only replaces the champion if it clearly wins.

3. **Streaming done carefully.** Entity-keyed Kafka partitions, retries with a dead-letter queue, manual offset commits, and Prometheus, Grafana and Alertmanager watching the whole thing.

Straight talk: it runs on simulated data, so the numbers compare models with each other, not real sensors. I haven't hit the throughput target yet (119 events/s against 500), and contextual anomalies are still the weakest result. Both gaps are written up in the repo.

Code, architecture decisions and model cards: https://github.com/BuildbyArindam/Supply_Chain_Anomaly_Detection_System

What should an alerting system learn from your team's feedback?

#MachineLearning #ApacheKafka #MLOps #PyTorch #DataScience
