"""
RealTimeMine.py - Robust NJ Transit API Scrubber for Flatland-RL GANN Training
Author: Agentic Train Scheduler Team
Description: Polling script designed for high-availability HPC cluster deployment (up to 72 hrs).
"""

import os
import sys
import time
import json
import signal
import logging
import requests
from datetime import datetime, timedelta

# ==============================================================================
# CONFIGURATION & ENVIRONMENT SECURITY
# ==============================================================================
RUN_MODE = os.getenv("NJT_RUN_MODE", "TEST").upper()  # "TEST" or "PRODUCTION"

# Load credentials from environment variables to keep version control safe
USERNAME = os.getenv("NJT_API_USERNAME")
PASSWORD = os.getenv("NJT_API_PASSWORD")

CONFIG = {
    "TEST": {
        "BASE_URL": "https://testraildata.njtransit.com/api/TrainData",
        "DURATION_HOURS": 2.0,
        "POLL_INTERVAL_SEC": 30,
        "DATA_DIR": os.getenv("NJT_DATA_DIR", "./data_test_run"),
    },
    "PRODUCTION": {
        "BASE_URL": "https://raildata.njtransit.com/api/TrainData",
        "DURATION_HOURS": 72.0,  # Max 72 Hours HPC limit
        "POLL_INTERVAL_SEC": 20,
        "DATA_DIR": os.getenv("NJT_DATA_DIR", "./data_production_run"),
    }
}

if RUN_MODE not in CONFIG:
    raise ValueError(f"Invalid RUN_MODE: {RUN_MODE}. Must be 'TEST' or 'PRODUCTION'.")

ACTIVE_CFG = CONFIG[RUN_MODE]
os.makedirs(ACTIVE_CFG["DATA_DIR"], exist_ok=True)

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(ACTIVE_CFG["DATA_DIR"], "miner.log")),
        logging.StreamHandler(sys.stdout)
    ]
)

# Graceful HPC Termination Flag
RUNNING = True

def handle_shutdown_signal(signum, frame):
    global RUNNING
    logging.warning(f"Received termination signal ({signum}). Flushing buffers and stopping gracefully...")
    RUNNING = False

# Register HPC cluster signals (SIGTERM for SLURM/PBS time limits, SIGINT for Ctrl+C)
signal.signal(signal.SIGTERM, handle_shutdown_signal)
signal.signal(signal.SIGINT, handle_shutdown_signal)

# ==============================================================================
# API CLIENT IMPLEMENTATION
# ==============================================================================
class NJTransitAPIClient:
    def __init__(self, base_url, username, password):
        self.base_url = base_url
        self.username = username
        self.password = password
        self.token = None
        self.session = requests.Session()

    def _post(self, endpoint: str, data: dict, retries: int = 3) -> dict:
        url = f"{self.base_url}/{endpoint}"
        form_data = {k: (None, str(v)) for k, v in data.items()}
        
        for attempt in range(retries):
            try:
                response = self.session.post(url, files=form_data, timeout=15)
                response.raise_for_status()
                
                if not response.text.strip():
                    return None
                    
                json_data = response.json()
                
                if isinstance(json_data, dict) and json_data.get("errorMessage") == "Invalid token.":
                    logging.warning("API Token expired. Requesting refresh...")
                    if self.get_token():
                        data["token"] = self.token
                        form_data = {k: (None, str(v)) for k, v in data.items()}
                        continue
                    else:
                        return None
                    
                return json_data

            except Exception as e:
                logging.warning(f"Attempt {attempt + 1} failed for endpoint '{endpoint}': {e}")
                time.sleep(2 ** attempt)
                
        logging.error(f"HTTP POST request to '{endpoint}' failed after {retries} retries.")
        return None

    def get_token(self) -> bool:
        if not self.username or not self.password:
            logging.critical("API credentials missing! Set NJT_API_USERNAME and NJT_API_PASSWORD environment variables.")
            return False
            
        logging.info("Authenticating with NJ Transit API...")
        payload = {"username": self.username, "password": self.password}
        result = self._post("getToken", payload)
        
        if result and result.get("Authenticated") == "True":
            self.token = result.get("UserToken")
            logging.info("Authentication successful.")
            return True
        else:
            logging.error(f"Authentication failed: {result}")
            return False

    def get_station_schedule(self, station: str = "", njt_only: bool = False) -> dict:
        payload = {"token": self.token, "station": station, "NJTOnly": str(njt_only).lower()}
        return self._post("getStationSchedule", payload)

    def get_vehicle_data(self) -> list:
        payload = {"token": self.token}
        return self._post("getVehicleData", payload)

    def get_station_msg(self, station: str = "NP") -> list:
        payload = {"token": self.token, "station": station, "line": ""}
        return self._post("getStationMSG", payload)

# ==============================================================================
# MAIN ENGINE
# ==============================================================================
def run_miner():
    client = NJTransitAPIClient(ACTIVE_CFG["BASE_URL"], USERNAME, PASSWORD)
    
    if not client.get_token():
        logging.critical("Failed initial token authentication. Aborting run.")
        sys.exit(1)

    start_time = datetime.now()
    end_time = start_time + timedelta(hours=ACTIVE_CFG["DURATION_HOURS"])
    
    logging.info(f"--- MINER LAUNCHED IN [{RUN_MODE}] MODE ---")
    logging.info(f"Target Start: {start_time.isoformat()}")
    logging.info(f"Target End:   {end_time.isoformat()}")

    last_schedule_fetch = None

    while RUNNING and datetime.now() < end_time:
        loop_start = time.time()
        now = datetime.now()

        # Daily schedule snapshot (Trigger at startup or post-midnight)
        if last_schedule_fetch is None or (now.hour == 0 and now.day != last_schedule_fetch.day):
            logging.info("Fetching daily 27-hour schedule snapshot...")
            sched_data = client.get_station_schedule(station="")
            if sched_data:
                sched_file = os.path.join(
                    ACTIVE_CFG["DATA_DIR"], 
                    f"schedule_snapshot_{now.strftime('%Y%m%d_%H%M%S')}.json"
                )
                with open(sched_file, "w") as f:
                    json.dump(sched_data, f, indent=2)
                last_schedule_fetch = now

        # Live telemetry collection
        vehicles = client.get_vehicle_data()
        if vehicles:
            timestamp_str = now.strftime("%Y%m%d_%H%M%S")
            veh_file = os.path.join(ACTIVE_CFG["DATA_DIR"], f"vehicles_{timestamp_str}.json")
            with open(veh_file, "w") as f:
                json.dump(vehicles, f)
            logging.info(f"Persisted telemetry for {len(vehicles) if isinstance(vehicles, list) else 0} active trains.")

        # Station alerts collection
        alerts = client.get_station_msg(station="NP")
        if alerts:
            alert_file = os.path.join(ACTIVE_CFG["DATA_DIR"], f"alerts_{now.strftime('%Y%m%d')}.json")
            with open(alert_file, "a") as f:
                f.write(json.dumps({"timestamp": now.isoformat(), "alerts": alerts}) + "\n")

        # Dynamic sleep adjustment to maintain loop frequency
        elapsed = time.time() - loop_start
        sleep_time = max(0.0, ACTIVE_CFG["POLL_INTERVAL_SEC"] - elapsed)
        time.sleep(sleep_time)

    logging.info(f"Miner execution completed cleanly. Total Duration: {datetime.now() - start_time}")

if __name__ == "__main__":
    run_miner()
