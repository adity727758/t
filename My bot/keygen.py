#!/usr/bin/env python3
"""
API Key Generator - Simple Command Line Tool
Only for Admin/Owner use
Usage: python3 keygen.py <command> [options]
"""

import sys
import os
from datetime import datetime
from dotenv import load_dotenv
from pymongo import MongoClient
import uuid
import getpass

# Load environment
load_dotenv()

# MongoDB connection
MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "Noah")
ADMIN_IDS = [int(id.strip()) for id in os.getenv("ADMIN_IDS", "6479495033").split(",")]
MASTER_OWNER_ID = int(os.getenv("MASTER_OWNER_ID", ADMIN_IDS[0] if ADMIN_IDS else 0))

client = MongoClient(MONGODB_URI)
db = client[DATABASE_NAME]
keys_collection = db["api_keys"]

# ==================== AUTHENTICATION ====================

def is_authorized() -> bool:
    """Check if current user is admin or owner"""
    print("\n🔐 Authorization Required")
    print("This tool can only be used by Bot Admin/Owner")
    
    # Try to get user ID from environment or input
    user_id_str = input("Enter your Telegram User ID: ").strip()
    
    try:
        user_id = int(user_id_str)
    except ValueError:
        print("❌ Invalid User ID format!")
        return False
    
    if user_id == MASTER_OWNER_ID or user_id in ADMIN_IDS:
        print(f"✅ Authorized! Welcome Admin/Owner.")
        return True
    else:
        print("❌ Unauthorized! Only Bot Admin/Owner can use this tool.")
        return False

# ==================== COMMANDS ====================

def generate_key(owner, concurrent=1, max_duration=240, min_duration=30, expiry_hours=24, rate=10):
    """Generate new API key"""
    key_id = str(uuid.uuid4())
    key_string = f"KEY_{key_id[:8]}_{uuid.uuid4().hex[:8]}"
    
    key_data = {
        "key_id": key_id,
        "key_string": key_string,
        "owner": owner,
        "created_at": datetime.now(),
        "expires_at": datetime.now(),
        "max_concurrent": int(concurrent),
        "max_duration": int(max_duration),
        "min_duration": int(min_duration),
        "max_attacks_per_hour": int(rate),
        "attack_count_today": 0,
        "total_attacks_used": 0,
        "last_reset": datetime.now(),
        "is_active": True,
        "plan_type": "custom",
        "created_by": "cli"
    }
    
    # Set expiry
    from datetime import timedelta
    key_data["expires_at"] = key_data["created_at"] + timedelta(hours=int(expiry_hours))
    
    keys_collection.insert_one(key_data)
    
    print("\n" + "="*60)
    print("✅ API KEY GENERATED SUCCESSFULLY")
    print("="*60)
    print(f"\n🔑 API_KEY={key_string}")
    print(f"👤 OWNER={owner}")
    print(f"⚡ CONCURRENT={concurrent}")
    print(f"⏱️ DURATION={min_duration}-{max_duration}s")
    print(f"⏰ EXPIRES={key_data['expires_at'].strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📊 RATE={rate}/hour")
    print("="*60)
    
    # Save to file for easy sharing
    with open("generated_api_keys.txt", "a") as f:
        f.write(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
        f.write(f"Owner: {owner}\n")
        f.write(f"API_KEY={key_string}\n")
        f.write(f"Limits: {concurrent}c | {min_duration}-{max_duration}s | {rate}/hr\n")
        f.write(f"Expires: {key_data['expires_at'].strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("-"*50 + "\n")
    
    print(f"\n💾 Key info saved to: generated_api_keys.txt")
    
    return key_string

def list_keys():
    """List all keys"""
    keys = list(keys_collection.find({}, {"_id": 0, "key_string": 1, "owner": 1, "expires_at": 1, "is_active": 1, "max_concurrent": 1}))
    
    if not keys:
        print("❌ No API keys found")
        return
    
    print("\n" + "="*80)
    print(f"{'STATUS':<8} {'API KEY':<30} {'OWNER':<15} {'CONC':<6} {'EXPIRES'}")
    print("="*80)
    
    for key in keys:
        is_expired = key.get("expires_at") < datetime.now() if key.get("expires_at") else False
        status = "✅" if key.get("is_active") and not is_expired else "❌"
        key_short = key["key_string"][:25]
        owner = key.get("owner", "unknown")[:12]
        concurrent = key.get("max_concurrent", 1)
        expires = key["expires_at"].strftime("%Y-%m-%d") if key.get("expires_at") else "No expiry"
        print(f"{status:<8} {key_short:<30} {owner:<15} {concurrent:<6} {expires}")

def revoke_key(key_string):
    """Revoke/Deactivate a key"""
    key = keys_collection.find_one({"key_string": key_string})
    if not key:
        print(f"❌ Key not found: {key_string[:30]}...")
        return
    
    result = keys_collection.update_one(
        {"key_string": key_string},
        {"$set": {"is_active": False, "revoked_at": datetime.now()}}
    )
    
    if result.modified_count > 0:
        print(f"✅ Key revoked: {key_string[:30]}...")
        print(f"   Owner: {key.get('owner', 'N/A')}")
        print(f"   Previously expired: {key.get('expires_at').strftime('%Y-%m-%d %H:%M:%S') if key.get('expires_at') else 'N/A'}")
    else:
        print(f"❌ Key not found: {key_string[:30]}...")

def activate_key(key_string):
    """Activate a revoked key"""
    key = keys_collection.find_one({"key_string": key_string})
    if not key:
        print(f"❌ Key not found: {key_string[:30]}...")
        return
    
    result = keys_collection.update_one(
        {"key_string": key_string},
        {"$set": {"is_active": True}}
    )
    
    if result.modified_count > 0:
        print(f"✅ Key activated: {key_string[:30]}...")
        print(f"   Owner: {key.get('owner', 'N/A')}")
    else:
        print(f"❌ Key not found: {key_string[:30]}...")

def extend_key(key_string, hours):
    """Extend key expiry"""
    key = keys_collection.find_one({"key_string": key_string})
    if not key:
        print(f"❌ Key not found: {key_string[:30]}...")
        return
    
    from datetime import timedelta
    old_expiry = key["expires_at"]
    new_expiry = old_expiry + timedelta(hours=int(hours))
    
    keys_collection.update_one(
        {"key_string": key_string},
        {"$set": {"expires_at": new_expiry}}
    )
    
    print(f"✅ Key extended by {hours} hours")
    print(f"   Old expiry: {old_expiry.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   New expiry: {new_expiry.strftime('%Y-%m-%d %H:%M:%S')}")

def key_info(key_string):
    """Get key information"""
    key = keys_collection.find_one({"key_string": key_string}, {"_id": 0})
    
    if key:
        print("\n" + "="*55)
        print("📊 API KEY INFORMATION")
        print("="*55)
        print(f"🔑 Key: {key['key_string']}")
        print(f"👤 Owner: {key.get('owner', 'N/A')}")
        print(f"📅 Created: {key['created_at'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"⏰ Expires: {key['expires_at'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"✅ Active: {key.get('is_active', True)}")
        print(f"⚡ Max Concurrent: {key.get('max_concurrent', 1)}")
        print(f"⏱️ Duration: {key.get('min_duration', 30)}-{key.get('max_duration', 240)}s")
        print(f"📊 Rate Limit: {key.get('max_attacks_per_hour', 10)}/hour")
        print(f"🎯 Total Attacks Used: {key.get('total_attacks_used', 0)}")
        print(f"🔄 Attacks Today: {key.get('attack_count_today', 0)}")
        
        # Calculate days left
        days_left = (key['expires_at'] - datetime.now()).days
        hours_left = int((key['expires_at'] - datetime.now()).seconds / 3600)
        print(f"⏳ Days Left: {days_left} days, {hours_left} hours")
        print("="*55)
    else:
        print("❌ API key not found!")

def stats():
    """Show statistics"""
    total = keys_collection.count_documents({})
    active = keys_collection.count_documents({"is_active": True})
    expired = keys_collection.count_documents({"expires_at": {"$lt": datetime.now()}})
    revoked = keys_collection.count_documents({"is_active": False, "revoked_at": {"$exists": True}})
    
    # Total attacks
    pipeline = [{"$group": {"_id": None, "total": {"$sum": "$total_attacks_used"}}}]
    result = list(keys_collection.aggregate(pipeline))
    total_attacks = result[0]["total"] if result else 0
    
    # Active keys (not expired)
    active_not_expired = keys_collection.count_documents({
        "is_active": True,
        "expires_at": {"$gt": datetime.now()}
    })
    
    print("\n" + "="*45)
    print("📊 API KEY SYSTEM STATISTICS")
    print("="*45)
    print(f"🔑 Total Keys: {total}")
    print(f"✅ Active Keys: {active_not_expired}")
    print(f"❌ Expired Keys: {expired}")
    print(f"🚫 Revoked Keys: {revoked}")
    print(f"🎯 Total Attacks: {total_attacks}")
    print("="*45)

def delete_expired():
    """Delete expired keys (older than 30 days)"""
    from datetime import timedelta
    old_date = datetime.now() - timedelta(days=30)
    
    # Count first
    to_delete = keys_collection.count_documents({"expires_at": {"$lt": old_date}})
    
    if to_delete == 0:
        print("✅ No expired keys older than 30 days found.")
        return
    
    print(f"⚠️ Found {to_delete} expired keys older than 30 days")
    confirm = input(f"Are you sure you want to delete {to_delete} keys? (yes/no): ").strip().lower()
    
    if confirm == "yes":
        result = keys_collection.delete_many({"expires_at": {"$lt": old_date}})
        print(f"✅ Deleted {result.deleted_count} expired keys")
    else:
        print("❌ Operation cancelled")

def interactive_mode():
    """Interactive mode for easy key generation"""
    print("\n" + "="*50)
    print("🔑 INTERACTIVE API KEY GENERATOR")
    print("="*50)
    
    owner = input("👤 Owner name: ").strip()
    if not owner:
        owner = f"user_{uuid.uuid4().hex[:6]}"
    
    print("\n⚙️ Limits (press Enter for defaults):")
    
    concurrent = input("   Max Concurrent Attacks [1]: ").strip()
    concurrent = int(concurrent) if concurrent else 1
    
    max_dur = input("   Max Duration (seconds) [240]: ").strip()
    max_duration = int(max_dur) if max_dur else 240
    
    min_dur = input("   Min Duration (seconds) [30]: ").strip()
    min_duration = int(min_dur) if min_dur else 30
    
    expiry = input("   Expiry (hours) [24]: ").strip()
    expiry_hours = int(expiry) if expiry else 24
    
    rate = input("   Max Attacks per Hour [10]: ").strip()
    max_attacks_per_hour = int(rate) if rate else 10
    
    print("\n" + "-"*50)
    generate_key(owner, concurrent, max_duration, min_duration, expiry_hours, max_attacks_per_hour)

# ==================== HELP ====================

def show_help():
    print("""
🔑 API KEY GENERATOR - COMMANDS (Admin/Owner Only)
==================================================

Generate new key:
  python3 keygen.py gen <owner> [concurrent] [max_duration] [min_duration] [expiry_hours] [rate]

Examples:
  python3 keygen.py gen rahul
  python3 keygen.py gen rahul 2 180 60 72 20
  python3 keygen.py gen "John Doe" 1 240 30 24 10

Interactive mode (easy):
  python3 keygen.py interactive

List all keys:
  python3 keygen.py list

Get key info:
  python3 keygen.py info KEY_xxxxxxxx_xxxxxxxx

Revoke key:
  python3 keygen.py revoke KEY_xxxxxxxx_xxxxxxxx

Activate key:
  python3 keygen.py activate KEY_xxxxxxxx_xxxxxxxx

Extend key:
  python3 keygen.py extend KEY_xxxxxxxx_xxxxxxxx 48

Statistics:
  python3 keygen.py stats

Delete expired keys (older than 30 days):
  python3 keygen.py clean

Help:
  python3 keygen.py help
""")

# ==================== MAIN ====================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        show_help()
        sys.exit(0)
    
    command = sys.argv[1].lower()
    
    # Skip auth for help command
    if command != "help":
        if not is_authorized():
            sys.exit(1)
    
    if command == "gen" and len(sys.argv) >= 3:
        owner = sys.argv[2]
        concurrent = sys.argv[3] if len(sys.argv) > 3 else 1
        max_dur = sys.argv[4] if len(sys.argv) > 4 else 240
        min_dur = sys.argv[5] if len(sys.argv) > 5 else 30
        expiry = sys.argv[6] if len(sys.argv) > 6 else 24
        rate = sys.argv[7] if len(sys.argv) > 7 else 10
        generate_key(owner, concurrent, max_dur, min_dur, expiry, rate)
    
    elif command == "interactive":
        interactive_mode()
    
    elif command == "list":
        list_keys()
    
    elif command == "info" and len(sys.argv) >= 3:
        key_info(sys.argv[2])
    
    elif command == "revoke" and len(sys.argv) >= 3:
        revoke_key(sys.argv[2])
    
    elif command == "activate" and len(sys.argv) >= 3:
        activate_key(sys.argv[2])
    
    elif command == "extend" and len(sys.argv) >= 4:
        extend_key(sys.argv[2], sys.argv[3])
    
    elif command == "stats":
        stats()
    
    elif command == "clean":
        delete_expired()
    
    elif command == "help":
        show_help()
    
    else:
        print(f"❌ Unknown command: {command}")
        print("Type 'python3 keygen.py help' for usage")
        sys.exit(1)