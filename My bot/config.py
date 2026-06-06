import os
from dotenv import load_dotenv

load_dotenv()

# Bot Configuration
BOT_TOKEN = os.getenv("BOT_TOKEN")
MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "panel")
API_URL = os.getenv("API_URL")
API_KEY = os.getenv("API_KEY")

# Admin/Owner Configuration
ADMIN_IDS = [int(id.strip()) for id in os.getenv("ADMIN_IDS", "6479495033").split(",")]
MASTER_OWNER_ID = int(os.getenv("MASTER_OWNER_ID", ADMIN_IDS[0] if ADMIN_IDS else 0))  # Main owner who can add/remove owners

# Attack Configuration
MAX_CONCURRENT_ATTACKS_PER_USER = int(os.getenv("MAX_CONCURRENT_ATTACKS_PER_USER", "1"))
MAX_TOTAL_CONCURRENT_ATTACKS = int(os.getenv("MAX_TOTAL_CONCURRENT_ATTACKS", "5"))
MAX_ATTACK_DURATION = int(os.getenv("MAX_ATTACK_DURATION", "240"))
MIN_ATTACK_DURATION = int(os.getenv("MIN_ATTACK_DURATION", "30"))

# Trial Configuration
TRIAL_DURATION_HOURS = int(os.getenv("TRIAL_DURATION_HOURS", "3"))
MAX_TRIAL_KEYS_PER_COMMAND = int(os.getenv("MAX_TRIAL_KEYS_PER_COMMAND", "50"))
TRIAL_ATTACKS_LIMIT = int(os.getenv("TRIAL_ATTACKS_LIMIT", "5"))

# Blocked ports (common ports that are blocked)
BLOCKED_PORTS = {
    443,  # VNC
    8080,  # HTTP Alternate
    8700,  # Custom
    9031,  # Custom
    17500, # Custom
    20000, # Custom
    20001, # Custom
    20002  # Custom
}
MIN_PORT = 1
MAX_PORT = 65535