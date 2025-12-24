import time
from scrape_new_msg import update_messages_once
from update_conversations import update_conversations_once
from update_slices import update_slices_once

POLL_INTERVAL = 60  # seconds

def run_pipeline():
    while True:
        print("\n=== PIPELINE TICK ===")

        update_messages_once()

        update_conversations_once()

        update_slices_once()

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    run_pipeline()
