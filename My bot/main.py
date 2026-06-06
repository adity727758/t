import asyncio
import logging
import os
from telegram import Update
from telegram.ext import Application

from config import (
    BOT_TOKEN, MONGODB_URI, DATABASE_NAME, API_URL, API_KEY,
    ADMIN_IDS, MASTER_OWNER_ID, MAX_CONCURRENT_ATTACKS_PER_USER, MAX_TOTAL_CONCURRENT_ATTACKS,
    MAX_ATTACK_DURATION, MIN_ATTACK_DURATION, TRIAL_DURATION_HOURS,
    MAX_TRIAL_KEYS_PER_COMMAND, TRIAL_ATTACKS_LIMIT, BLOCKED_PORTS
)
from database import Database, get_current_time
from utils.api_client import APIClient
from utils.decorators import set_admin_ids, set_master_owner_id
from handlers.attack import AttackManager, register_attack_handlers
from handlers import (
    register_admin_handlers, register_user_handlers, register_reseller_handlers,
    register_trial_handlers, register_hosting_handlers, register_broadcast_handlers,
    register_referral_handlers, register_owner_handlers, register_blockuser_handlers
)
from handlers.apk import register_apk_handlers

# ==================== MERGED API IMPORT (Dummy + Panel together) ====================
from merged_api import start_merged_api

# ==================== KEY MANAGER IMPORT ====================
from key_manager_mongo import KeyManager

# ==================== PANEL BOT IMPORT (commands already inside) ====================
from panel_bot import register_panel_commands

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Create config object for passing around
class Config:
    def __init__(self):
        self.ADMIN_IDS = ADMIN_IDS
        self.MASTER_OWNER_ID = MASTER_OWNER_ID
        self.MAX_CONCURRENT_ATTACKS_PER_USER = MAX_CONCURRENT_ATTACKS_PER_USER
        self.MAX_TOTAL_CONCURRENT_ATTACKS = MAX_TOTAL_CONCURRENT_ATTACKS
        self.MAX_ATTACK_DURATION = MAX_ATTACK_DURATION
        self.MIN_ATTACK_DURATION = MIN_ATTACK_DURATION
        self.TRIAL_DURATION_HOURS = TRIAL_DURATION_HOURS
        self.MAX_TRIAL_KEYS_PER_COMMAND = MAX_TRIAL_KEYS_PER_COMMAND
        self.TRIAL_ATTACKS_LIMIT = TRIAL_ATTACKS_LIMIT
        self.BLOCKED_PORTS = BLOCKED_PORTS

config = Config()

# Set admin IDs and master owner ID for decorators
set_admin_ids(ADMIN_IDS)
set_master_owner_id(MASTER_OWNER_ID)

# Initialize database and API client
print("🔄 Initializing database connection...")
db = Database(MONGODB_URI, DATABASE_NAME, TRIAL_DURATION_HOURS)
print("✅ Database initialized successfully!")

# Initialize Key Manager
print("🔄 Initializing Key Manager...")
key_manager = KeyManager()
print("✅ Key Manager initialized!")

# Initialize API client (without proxy)
print(f"🔄 Initializing API client...")
print(f"🌐 API URL: {API_URL}")
api_client = APIClient(API_URL, API_KEY, MAX_ATTACK_DURATION)
attack_manager = AttackManager(db, api_client, config)

print(f"🕐 Current UTC Time: {get_current_time().strftime('%Y-%m-%d %H:%M:%S UTC')}")

# ==================== START MERGED API SERVER (Dummy + Panel on same port) ====================
print("\n" + "="*50)
print("🎯 STARTING MERGED API SERVER (Dummy + Panel)...")
print("="*50)
merged_api_thread = start_merged_api()  # This starts both APIs on port 5000
# ========================================================================

async def background_tasks(application):
    """Run background tasks - attack completion monitoring"""
    while True:
        try:
            await attack_manager.check_attack_completion(application)
        except Exception as e:
            logger.error(f"Background tasks error: {e}")
        await asyncio.sleep(5)

async def cleanup_tasks():
    """Run cleanup tasks - expired users, keys, resellers"""
    while True:
        try:
            # Check and revoke expired users
            revoked_users = db.check_and_revoke_expired_users()
            if revoked_users > 0:
                logger.info(f"Auto-revoked {revoked_users} expired users")
            
            # Delete expired keys
            deleted_keys = db.delete_expired_keys()
            if deleted_keys > 0:
                logger.info(f"Deleted {deleted_keys} expired keys")
            
            # Auto remove expired resellers
            db.update_all_reseller_expiry()
            
            # Delete expired API keys from key manager
            deleted_api_keys = key_manager.delete_expired_keys()
            if deleted_api_keys > 0:
                logger.info(f"Deleted {deleted_api_keys} expired API keys")
            
        except Exception as e:
            logger.error(f"Cleanup tasks error: {e}")
        await asyncio.sleep(3600)

async def referral_expiry_check():
    """Background task to check expired referral codes and revoke access"""
    while True:
        try:
            from database import get_current_time, make_aware
            current_time = get_current_time()
            
            # Find expired referral codes that are still active
            expired_codes = db.db.referral_codes.find({
                "expires_at": {"$lt": current_time},
                "is_active": True
            })
            
            revoked_count = 0
            codes_processed = 0
            
            for referral in expired_codes:
                code = referral.get('code')
                users_redeemed = referral.get('users_redeemed', [])
                
                # Revoke reseller access for all users who redeemed this code
                for user_info in users_redeemed:
                    user_id = user_info.get('user_id')
                    if user_id and db.is_reseller(user_id):
                        db.remove_reseller(user_id)
                        revoked_count += 1
                        logger.info(f"Revoked reseller access for {user_id} due to expired referral code {code}")
                
                # Mark code as inactive
                db.db.referral_codes.update_one(
                    {"code": code},
                    {"$set": {"is_active": False, "expired_at": current_time}}
                )
                codes_processed += 1
            
            if codes_processed > 0 or revoked_count > 0:
                logger.info(f"Referral expiry check: Processed {codes_processed} codes, Revoked {revoked_count} users")
            
            await asyncio.sleep(3600)  # Check every hour
            
        except Exception as e:
            logger.error(f"Referral expiry check error: {e}")
            await asyncio.sleep(3600)

async def error_handler(update: Update, context):
    """Global error handler"""
    logger.error(f"Update {update} caused error {context.error}")
    if update and update.effective_message:
        try:
            await update.effective_message.reply_text(
                "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                "     AN ERROR OCCURRED\n"
                "❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                "Please try again later or contact admin.\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ Powered by ALL IN ONE "
            )
        except:
            pass

def main():
    """Main function to run the bot"""
    application = Application.builder().token(BOT_TOKEN).build()
    
    # Register all handlers
    print("📝 Registering handlers...")
    register_admin_handlers(application, db, config)
    register_user_handlers(application, db, config)  # Key commands inside user.py
    register_reseller_handlers(application, db, config)
    register_trial_handlers(application, db, config)
    register_hosting_handlers(application, db, config, api_client)
    register_broadcast_handlers(application, db, config)
    register_attack_handlers(application, attack_manager)
    register_referral_handlers(application, db, config)
    register_owner_handlers(application, db, config)
    register_blockuser_handlers(application, db, config)
    register_apk_handlers(application, db, config)
    
    # Register Panel Bot commands (from panel_bot.py)
    register_panel_commands(application)
    
    print("✅ All handlers registered!")
    
    # Add error handler
    application.add_error_handler(error_handler)
    
    # Create required directories
    os.makedirs("hosted_bots", exist_ok=True)
    os.makedirs("apk_files", exist_ok=True)
    
    # Print startup information
    print("\n" + "="*50)
    print("🤖 BOT STARTING...")
    print("="*50)
    print(f"👑 Master Owner ID: {MASTER_OWNER_ID}")
    print(f"👑 Admin IDs: {ADMIN_IDS}")
    print(f"🎮 Max Concurrent Per User: {MAX_CONCURRENT_ATTACKS_PER_USER}")
    print(f"🌍 Max Total Concurrent: {MAX_TOTAL_CONCURRENT_ATTACKS}")
    print(f"⏱️ Max Attack Duration: {MAX_ATTACK_DURATION} seconds")
    print(f"🎟️ Trial Duration: {TRIAL_DURATION_HOURS} hours")
    print(f"🎯 Trial Attacks Limit: {TRIAL_ATTACKS_LIMIT} free attacks")
    print(f"🎟️ Referral System: ENABLED")
    print(f"👑 Owner System: ENABLED")
    print(f"🚫 Block User System: ENABLED")
    print(f"📱 APK Management System: ENABLED")
    print(f"🔑 Key Management System: ENABLED")
    print(f"🔓 Merged API System: ENABLED (Dummy + Panel on port 5000)")
    print(f"🔓 Proxy Disabled: Direct connection")
    print("="*50)
    print("✅ Bot is running! Press Ctrl+C to stop.")
    print("="*50 + "\n")
    
    # Run background tasks
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.create_task(background_tasks(application))
    loop.create_task(cleanup_tasks())
    loop.create_task(referral_expiry_check())
    
    # Start polling
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Bot stopped by user")
        print("🛑 Merged API also stopped")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        logger.error(f"Fatal error: {e}")