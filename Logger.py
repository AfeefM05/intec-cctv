import json
import os
import uuid
from datetime import datetime

class Logger:
    def __init__(self):
        self.path = "logs"
        os.makedirs(self.path, exist_ok=True)
        # Cache for debounce: { "User_1": (datetime_object, "ENTRY") }
        self.cache = {}

    def log(self, user_id, event):
        """
        Logs Entry/Exit to a daily JSON file with a 5-second debounce.
        Naming Convention: logs/log_YYYY-MM-DD.json
        """
        now = datetime.now()

        # 1. Debounce Logic (Prevent spamming)
        if user_id in self.cache:
            last_time, last_evt = self.cache[user_id]
            # If same event happens within 5 seconds, ignore it
            if last_evt == event and (now - last_time).total_seconds() < 5:
                return

        # 2. File Naming (Requested Convention)
        filename = f"log_{now.strftime('%Y-%m-%d')}.json"
        file_path = os.path.join(self.path, filename)

        # 3. Create Log Entry
        new_entry = {
            "log_id": str(uuid.uuid4()),
            "user_id": user_id,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "event": event
        }

        # 4. Read -> Append -> Write
        current_data = []
        
        # If file exists, load current logs
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f:
                    current_data = json.load(f)
            except json.JSONDecodeError:
                current_data = [] # Handle empty/corrupt files

        current_data.append(new_entry)

        # Write back to file
        with open(file_path, 'w') as f:
            json.dump(current_data, f, indent=4)

        # 5. Update Cache & Console
        self.cache[user_id] = (now, event)
        print(f"[LOG] {user_id} : {event}")