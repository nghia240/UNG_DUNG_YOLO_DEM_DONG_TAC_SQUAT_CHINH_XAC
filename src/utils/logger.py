"""
logger.py
Ghi log kết quả tập luyện vào file CSV hoặc JSON.
"""

import csv
import json
import datetime
from pathlib import Path

class SquatLogger:
    def __init__(self, log_dir: str = "results/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = self.log_dir / f"session_{self.session_id}.csv"
        
        # Init CSV header
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Person_ID", "Count", "Phase", "Angle"])

    def log_step(self, person_id, count, phase, angle):
        """Ghi nhận một trạng thái vào log."""
        now = datetime.datetime.now().isoformat()
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([now, person_id, count, phase, angle])

    def save_summary(self, summary_data: dict):
        """Lưu tổng kết phiên tập vào file JSON."""
        summary_path = self.log_dir / f"summary_{self.session_id}.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=4, ensure_ascii=False)
        return summary_path
