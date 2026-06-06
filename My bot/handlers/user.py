import logging
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler

from utils.validators import get_blocked_ports_list
from utils.fonts import font_formatter, heading, smallcaps, altcaps, vip, format_text
from database import get_current_time, make_aware

logger = logging.getLogger(__name__)

def register_user_handlers(application, db, config):
    """Register all user commands"""
    
    # Helper function to check if user is blocked
    def is_user_blocked(user_id: int) -> bool:
        try:
            blocked = db.db.blocked_users.find_one({"user_id": user_id})
            return blocked is not None
        except:
            return False
    
    async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            user_id = update.effective_user.id
            username = update.effective_user.username or str(user_id)
            
            # Check if user is blocked
            if is_user_blocked(user_id):
                blocked_info = db.db.blocked_users.find_one({"user_id": user_id})
                reason = blocked_info.get('reason', 'No reason') if blocked_info else 'No reason'
                await update.message.reply_text(
                    f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                    f"     {heading('YOU ARE BLOCKED')}\n"
                    f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                    f"│    {smallcaps('from using this bot!')}\n"
                    f"│\n"
                    f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                    f"└─────────────────────────┘\n\n"
                    f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                return
            
            user = db.get_user(user_id)
            if not user:
                db.create_user(user_id, username)
            
            # Check if user is approved
            user_data = db.get_user(user_id)
            is_approved = user_data and user_data.get("approved", False)
            
            if is_approved:
                expires_at = user_data.get("expires_at")
                if expires_at:
                    expires_at = make_aware(expires_at)
                    days_left = (expires_at - get_current_time()).days
                    if days_left < 0:
                        days_left = 0
                else:
                    days_left = 0
                
                is_trial = user_data.get('is_trial', False)
                trial_text = "🎟️ TRIAL" if is_trial else "💎 PREMIUM"
                
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('WELCOME BACK!')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 👤 {smallcaps('USER')}: @{username}\n"
                    f"│ ✅ {smallcaps('STATUS')}: {smallcaps('ACTIVE')}\n"
                    f"│ 🎟️ {smallcaps('TYPE')}: {vip(trial_text)}\n"
                    f"│ 📅 {smallcaps('EXPIRES IN')}: {smallcaps(str(days_left))} {smallcaps('DAYS')}\n"
                    f"│ 🎮 {smallcaps('MAX CONCURRENT')}: {smallcaps(str(config.MAX_CONCURRENT_ATTACKS_PER_USER))}\n"
                    f"└─────────────────────────┘\n\n"
                    f"📱 {smallcaps('AVAILABLE COMMANDS')}:\n"
                    f"├─🔹 /attack ip port duration - {smallcaps(f'Launch attack (max {config.MAX_ATTACK_DURATION}s)')}\n"
                    f"├─🔹 /myattacks - {smallcaps('Check active attacks')}\n"
                    f"├─🔹 /myinfo - {smallcaps('View account info')}\n"
                    f"├─🔹 /mystats - {smallcaps('Attack statistics')}\n"
                    f"├─🔹 /blockedports - {smallcaps('Blocked ports')}\n"
                    f"├─🔹 /referral <code> - {smallcaps('Redeem referral code')}\n"
                    f"├─🔹 /price - {smallcaps('View pricing plans')}\n"
                    f"├─🔹 /apk - {smallcaps('Download latest APK file')}\n"
                    f"└─🔹 /help - {smallcaps('All commands')}\n\n"
                    f"⚠️ {smallcaps('RULES')}:\n"
                    f"├─• {smallcaps(f'{config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks at a time')}\n"
                    f"├─• {smallcaps('NO personal use (unless allowed)')}\n"
                    f"└─• {smallcaps('Use ONLY in authorized groups')}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            else:
                trial_attacks_used = db.get_user_trial_attacks_used(user_id)
                trial_completed = db.is_trial_completed(user_id)
                trial_limit = config.TRIAL_ATTACKS_LIMIT
                remaining = trial_limit - trial_attacks_used
                
                if trial_completed:
                    trial_status = f"✅ {smallcaps('COMPLETED')} ({trial_attacks_used}/{trial_limit} {smallcaps('used')})"
                    trial_message = smallcaps("⚠️ Your free trial is over! Purchase to continue.")
                else:
                    trial_status = f"🎟️ {smallcaps('ACTIVE')} ({remaining}/{trial_limit} {smallcaps('attacks left')})"
                    trial_message = vip(f"🎉 You have {remaining} free attacks remaining!")
                
                message = format_text(
                    f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                    f"     {heading('WELCOME TO BOT')}\n"
                    f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 👤 {smallcaps('USER')}: @{username}\n"
                    f"│ 📊 {smallcaps('TRIAL STATUS')}: {trial_status}\n"
                    f"└─────────────────────────┘\n\n"
                    f"{trial_message}\n\n"
                    f"📱 {smallcaps('AVAILABLE COMMANDS')}:\n"
                    f"├─🔹 /attack ip port duration - {smallcaps(f'Launch attack (max {config.MAX_ATTACK_DURATION}s)')}\n"
                    f"├─🔹 /myinfo - {smallcaps('View your info')}\n"
                    f"├─🔹 /mystats - {smallcaps('Attack statistics')}\n"
                    f"├─🔹 /blockedports - {smallcaps('Blocked ports')}\n"
                    f"├─🔹 /referral <code> - {smallcaps('Redeem referral code')}\n"
                    f"├─🔹 /price - {smallcaps('View pricing plans')}\n"
                    f"├─🔹 /apk - {smallcaps('Download latest APK file')}\n"
                    f"└─🔹 /help - {smallcaps('All commands')}\n\n"
                    f"💡 {smallcaps('TIPS')}:\n"
                    f"├─• {smallcaps(f'You get {trial_limit} FREE attacks!')}\n"
                    f"├─• {smallcaps(f'Each attack can last up to {config.MAX_ATTACK_DURATION}s')}\n"
                    f"├─• {smallcaps('After trial, purchase with')} /price\n"
                    f"└─• {smallcaps('Redeem key with')} /redeem [key]\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            
            await update.message.reply_text(message, parse_mode=None)
        except Exception as e:
            logger.error(f"Start command error: {e}")
            await update.message.reply_text("❌ An error occurred. Please try again later.")
    
    async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        
        # Check if user is blocked
        if is_user_blocked(user_id):
            blocked_info = db.db.blocked_users.find_one({"user_id": user_id})
            reason = blocked_info.get('reason', 'No reason') if blocked_info else 'No reason'
            await update.message.reply_text(
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                f"     {heading('YOU ARE BLOCKED')}\n"
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                f"│    {smallcaps('from using this bot!')}\n"
                f"│\n"
                f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            return
        
        is_admin = user_id in config.ADMIN_IDS
        is_reseller = db.is_reseller(user_id)
        user_data = db.get_user(user_id)
        is_approved = user_data and user_data.get("approved", False)
        
        message = format_text(
            f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n"
            f"     {heading('BOT COMMANDS')}\n"
            f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n\n"
        )
        
        message += f"📱 {smallcaps('USER COMMANDS')}:\n"
        message += f"├─🔹 /start - {smallcaps('Start')}\n"
        message += f"├─🔹 /help - {smallcaps('Show menu')}\n"
        message += f"├─🔹 /price - {smallcaps('pricing')}\n"
        message += f"├─🔹 /redeem [key] - {smallcaps('Redeem key')}\n"
        message += f"├─🔹 /referral <code> - {smallcaps('referral code')}\n"
        message += f"├─🔹 /apk - {smallcaps('Download latest APK file')}\n"
        
        if is_approved:
            message += f"├─🔹 /attack ip port duration - {smallcaps(f'Launch attack (max {config.MAX_ATTACK_DURATION}s)')}\n"
            message += f"├─🔹 /myattacks - {smallcaps('active attacks')}\n"
            message += f"├─🔹 /myinfo - {smallcaps('account info')}\n"
            message += f"├─🔹 /mystats - {smallcaps('Attack stats')}\n"
            message += f"├─🔹 /blockedports - {smallcaps('Blocked ports')}\n"
            message += f"└─🔹 ⚠️ {smallcaps(f'MAX CONCURRENT ATTACKS: {config.MAX_CONCURRENT_ATTACKS_PER_USER}')}\n"
        else:
            message += f"├─🔹 /attack ip port duration - {smallcaps('Launch attack (FREE TRIAL)')}\n"
            message += f"├─🔹 /myinfo - {smallcaps('acc info')}\n"
            message += f"├─🔹 /mystats - {smallcaps('Attack stats')}\n"
            message += f"├─🔹 /blockedports - {smallcaps('Blocked ports')}\n"
            message += f"└─🔹 🎟️ {smallcaps(f'FREE TRIAL: {config.TRIAL_ATTACKS_LIMIT} attacks!')}\n"
        
        if is_reseller or is_admin:
            message += f"\n💼 {smallcaps('RESELLER COMMANDS')}:\n"
            message += f"├─🔹 /genkey [days] - {smallcaps('Generate Key')}\n"
            message += f"├─🔹 /trial [count] - {smallcaps(f'Generate {config.TRIAL_DURATION_HOURS}h trial keys (₹{db.get_trial_key_price()}/key for resellers)')}\n"
            message += f"├─🔹 /trialstats - {smallcaps('trial stats')}\n"
            message += f"├─🔹 /keys - {smallcaps('keys')}\n"
            message += f"├─🔹 /mybalance - {smallcaps('Check balance')}\n"
        
        # ==================== API KEY MANAGEMENT COMMANDS (ADMIN ONLY) ====================
        if is_admin:
            message += f"\n🔑 {smallcaps('API KEY MANAGEMENT SYSTEM (Admin/Owner only)')}:\n"
            message += f"├─🔹 /apikey <owner> [concurrent] [max_dur] [min_dur] [expiry_hours] [rate] - {smallcaps('Generate API key for users')}\n"
            message += f"├─🔹 /apilist - {smallcaps('List all generated API keys')}\n"
            message += f"├─🔹 /apiinfo <key> - {smallcaps('information')}\n"
            message += f"├─🔹 /apirevoke <key> - {smallcaps('Revoke/deactivate')}\n"
            message += f"├─🔹 /apiextend <key> <hours> - {smallcaps('Extend')}\n"
            message += f"└─🔹 /apistats - {smallcaps('statistics')}\n"
            
            message += f"\n📝 {smallcaps('API KEY GENERATION EXAMPLES')}:\n"
            message += f"├─🔹 `/apikey rahul` - {smallcaps('Basic key (1 concurrent, 24h expiry, 10/hr)')}\n"
            message += f"├─🔹 `/apikey john 2 180 60 72 20` - {smallcaps('Premium key (2 concurrent, 180s max, 72h expiry, 20/hr)')}\n"
            message += f"└─🔹 `/apiextend KEY_xxxx 48` - {smallcaps('Add 48 hours to key expiry')}\n"
        
        if is_admin:
            message += f"\n👑 {smallcaps('OWNER MANAGEMENT COMMANDS (Master Owner only)')}:\n"
            message += f"├─🔹 /addowner <user_id> - {smallcaps('Addowner')}\n"
            message += f"├─🔹 /removeowner <user_id> - {smallcaps('Remove')}\n"
            message += f"├─🔹 /ownerslist - {smallcaps('allowners')}\n"
            message += f"├─🔹 /ownerinfo <user_id> - {smallcaps('ownerdetails')}\n"
            message += f"\n🚫 {smallcaps('BLOCK USER COMMANDS (Master Owner)')}:\n"
            message += f"├─🔹 /blockuser <id> [reason] - {smallcaps('Block a user')}\n"
            message += f"├─🔹 /unblockuser <id> - {smallcaps('Unblock a user')}\n"
            message += f"├─🔹 /blockedusers - {smallcaps('Listblocked')}\n"
            message += f"├─🔹 /checkblocked <id> - {smallcaps('Checkblocked')}\n"
            message += f"\n📱 {smallcaps('APK MANAGEMENT (MasterOwner)')}:\n"
            message += f"├─🔹 /uploadapk - {smallcaps('Uploadfile')}\n"
            message += f"├─🔹 /deleteapk <name> - {smallcaps('Deletefile')}\n"
            message += f"├─🔹 /apklist - {smallcaps('Listfiles')}\n"
            message += f"└─🔹 /setactiveapk <name> - {smallcaps('Setversion')}\n"
            
            message += f"\n👑 {smallcaps('ADMIN COMMANDS')}:\n"
            message += f"├─🔹 /approve [id] [days] - {smallcaps('Approve user')}\n"
            message += f"├─🔹 /disapprove [id] - {smallcaps('Disapprove user')}\n"
            message += f"├─🔹 /delkey [key] - {smallcaps('Delete key')}\n"
            message += f"├─🔹 /keys all - {smallcaps('View all keys')}\n"
            message += f"├─🔹 /addreseller [id] - {smallcaps('Add reseller')}\n"
            message += f"├─🔹 /addbalance [id] [amount] - {smallcaps('Add balance to reseller')}\n"
            message += f"├─🔹 /resellerbalance [id] - {smallcaps('Check reseller balance')}\n"
            message += f"├─🔹 /setresellerexpiry [id] [days] - {smallcaps('Set reseller expiry')}\n"
            message += f"├─🔹 /removereseller [id] - {smallcaps('Remove reseller')}\n"
            message += f"├─🔹 /resellers - {smallcaps('List resellers')}\n"
            message += f"├─🔹 /addpersonal [id] - {smallcaps('Allow personal use (single user)')}\n"
            message += f"├─🔹 /removepersonal [id] - {smallcaps('Revoke personal use (single user)')}\n"
            message += f"├─🔹 /allpersonal - {smallcaps('Enable global personal access (ALL users)')}\n"
            message += f"├─🔹 /removeallpersonal - {smallcaps('Disable global personal access')}\n"
            message += f"├─🔹 /personalstatus - {smallcaps('Check personal access status')}\n"
            message += f"├─🔹 /personalusers - {smallcaps('List personal users')}\n"
            message += f"├─🔹 /resettrial [id] - {smallcaps('Reset trial for specific user')}\n"
            message += f"├─🔹 /resetalltrial - {smallcaps('Reset trial for ALL users')}\n"
            message += f"├─🔹 /trialusers - {smallcaps('List all trial users')}\n"
            message += f"├─🔹 /addgroup [id] [name] - {smallcaps('Add allowed group')}\n"
            message += f"├─🔹 /removegroup [id] - {smallcaps('Remove group')}\n"
            message += f"├─🔹 /groups - {smallcaps('List groups')}\n"
            message += f"├─🔹 /users - {smallcaps('List users')}\n"
            message += f"├─🔹 /stats - {smallcaps('Bot statistics')}\n"
            message += f"├─🔹 /broadcast [msg] - {smallcaps('Send message to all users')}\n"
            message += f"├─🔹 /broadcast_test [msg] - {smallcaps('Test broadcast')}\n"
            message += f"├─🔹 /broadcast_status - {smallcaps('View broadcast history')}\n"
            message += f"├─🔹 /confirm_broadcast - {smallcaps('Confirm broadcast')}\n"
            message += f"├─🔹 /cancel_broadcast - {smallcaps('Cancel broadcast')}\n"
            message += f"└─🔹 /blockedports - {smallcaps('Blocked ports')}\n"
        
        # Bot Hosting Commands
        if is_admin:
            message += f"\n🤖 {smallcaps('BOT HOSTING SYSTEM (Master Owner only)')}:\n"
            message += f"├─🔹 /host [token] [owner_id] - {smallcaps('Host a bot')}\n"
            message += f"├─🔹 /myhosts - {smallcaps('View hosted bots')}\n"
            message += f"├─🔹 /stopbot [token] - {smallcaps('Stop a bot')}\n"
            message += f"├─🔹 /startbot [token] - {smallcaps('Start a bot')}\n"
            message += f"├─🔹 /delbot [token] - {smallcaps('Delete a bot')}\n"
            message += f"└─🔹 /allhosts - {smallcaps('View all hosted bots')}\n"
        
        # Referral Commands
        if is_admin:
            message += f"\n🎟️ {smallcaps('REFERRAL SYSTEM (Admin)')}:\n"
            message += f"├─🔹 /creferral <balance> <max_uses> <expiry_days> - {smallcaps('Create referral code')}\n"
            message += f"├─🔹 /referrallist - {smallcaps('List all referral codes')}\n"
            message += f"├─🔹 /referralstats - {smallcaps('View referral statistics')}\n"
            message += f"├─🔹 /deleterefcode <code> - {smallcaps('Delete referral code')}\n"
            message += f"├─🔹 /checkrefexpiry - {smallcaps('Check expired referrals')}\n"
            message += f"└─🔹 /refuserinfo <id> - {smallcaps('Get user referral info')}\n"
        
        message += format_text(
            f"\n⚠️ {smallcaps('IMPORTANT RULES')}:\n"
            f"├─• {smallcaps(f'{config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks per user at a time!')}\n"
            f"├─• {smallcaps(f'Global limit: {config.MAX_TOTAL_CONCURRENT_ATTACKS} attacks')}\n"
            f"├─• {smallcaps('NO personal/private use (unless allowed)')}\n"
            f"├─• {smallcaps('Use ONLY in authorized groups')}\n"
            f"├─• {smallcaps(f'Trial keys valid for {config.TRIAL_DURATION_HOURS} hours')}\n"
            f"├─• {smallcaps(f'FREE TRIAL: {config.TRIAL_ATTACKS_LIMIT} attacks for new users')}\n"
            f"└─• {smallcaps('Violation = Permanent ban')}\n"
            f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
        )
        
        await update.message.reply_text(message)
    
    async def price_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        
        # Check if user is blocked
        if is_user_blocked(user_id):
            blocked_info = db.db.blocked_users.find_one({"user_id": user_id})
            reason = blocked_info.get('reason', 'No reason') if blocked_info else 'No reason'
            await update.message.reply_text(
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                f"     {heading('YOU ARE BLOCKED')}\n"
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                f"│    {smallcaps('from using this bot!')}\n"
                f"│\n"
                f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            return
        
        try:
            user_data = db.get_user(user_id)
            is_approved = user_data and user_data.get("approved", False)
            
            message = format_text(
                f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n"
                f"     {heading('PRICING PLANS')}\n"
                f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n\n"
                f"┌─────────────────────────┐\n"
                f"│     {vip('VIP PLAN')}             │\n"
                f"├─────────────────────────┤\n"
                f"│ 💵 {smallcaps('PRICE')}: {vip('120rs')}\n"
                f"│ 📅 {smallcaps('DURATION')}: {smallcaps('1 DAY')}\n"
                f"│ 🎯 {smallcaps('ATTACKS')}: {smallcaps('UNLIMITED')}\n"
                f"│ ⚡ {smallcaps('MAX DURATION')}: {smallcaps(str(config.MAX_ATTACK_DURATION))}s\n"
                f"│ 🔄 {smallcaps('CONCURRENT')}: {smallcaps(str(config.MAX_CONCURRENT_ATTACKS_PER_USER))}\n"
                f"└─────────────────────────┘\n\n"
                f"┌─────────────────────────┐\n"
                f"│     {vip('VIP PLAN')}             │\n"
                f"├─────────────────────────┤\n"
                f"│ 💵 {smallcaps('PRICE')}: {vip('499rs')}\n"
                f"│ 📅 {smallcaps('DURATION')}: {smallcaps('7 DAYS')}\n"
                f"│ 🎯 {smallcaps('ATTACKS')}: {smallcaps('UNLIMITED')}\n"
                f"│ ⚡ {smallcaps('MAX DURATION')}: {smallcaps(str(config.MAX_ATTACK_DURATION))}s\n"
                f"│ 🔄 {smallcaps('CONCURRENT')}: {smallcaps(str(config.MAX_CONCURRENT_ATTACKS_PER_USER))}\n"
                f"└─────────────────────────┘\n\n"
                f"┌─────────────────────────┐\n"
                f"│     {vip('VIP PLAN')}             │\n"
                f"├─────────────────────────┤\n"
                f"│ 💵 {smallcaps('PRICE')}: {vip('1300rs')}\n"
                f"│ 📅 {smallcaps('DURATION')}: {smallcaps('30 DAYS')}\n"
                f"│ 🎯 {smallcaps('ATTACKS')}: {smallcaps('UNLIMITED')}\n"
                f"│ ⚡ {smallcaps('MAX DURATION')}: {smallcaps(str(config.MAX_ATTACK_DURATION))}s\n"
                f"│ 🔄 {smallcaps('CONCURRENT')}: {smallcaps(str(config.MAX_CONCURRENT_ATTACKS_PER_USER))}\n"
                f"└─────────────────────────┘\n\n"
            )
            
            if is_approved:
                expires_at = user_data.get("expires_at")
                if expires_at:
                    expires_at = make_aware(expires_at)
                    days_left = (expires_at - get_current_time()).days
                    if days_left < 0:
                        days_left = 0
                    message += format_text(
                        f"✅ {smallcaps('YOUR STATUS')}: {smallcaps('ACTIVE')}\n"
                        f"📅 {smallcaps('Days Remaining')}: {smallcaps(str(days_left))}\n\n"
                        f"💡 {smallcaps(f'You can run {config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!')}\n\n"
                        f"💡 {smallcaps('To extend your access')}:\n"
                        f"├─• {smallcaps('Contact: ADMIN')}\n"
                        f"└─• {smallcaps('Use new key with')} /redeem\n\n"
                    )
                else:
                    message += format_text(
                        f"✅ {smallcaps('YOUR STATUS')}: {smallcaps('ACTIVE')}\n\n"
                        f"💡 {smallcaps(f'You can run {config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!')}\n\n"
                        f"💡 {smallcaps('To extend your access')}:\n"
                        f"├─• {smallcaps('Contact: ADMIN')}\n"
                        f"└─• {smallcaps('Use new key with')} /redeem\n\n"
                    )
            else:
                trial_attacks_used = db.get_user_trial_attacks_used(user_id)
                trial_completed = db.is_trial_completed(user_id)
                remaining_trial = config.TRIAL_ATTACKS_LIMIT - trial_attacks_used
                
                if not trial_completed and remaining_trial > 0:
                    message += format_text(
                        f"🎟️ {smallcaps('YOUR TRIAL STATUS')}:\n"
                        f"├─ {smallcaps(f'FREE ATTACKS LEFT: {remaining_trial}/{config.TRIAL_ATTACKS_LIMIT}')}\n"
                        f"└─ {smallcaps('After trial, purchase to continue!')}\n\n"
                    )
                elif trial_completed:
                    message += format_text(
                        f"❌ {smallcaps('YOUR TRIAL IS OVER!')}\n"
                        f"├─ {smallcaps(f'Used: {trial_attacks_used}/{config.TRIAL_ATTACKS_LIMIT} attacks')}\n"
                        f"└─ {smallcaps('Purchase to continue using!')}\n\n"
                    )
                
                message += format_text(
                    f"💡 {smallcaps('TO PURCHASE')}:\n"
                    f"├─• {smallcaps('Contact: ADMIN')}\n"
                    f"├─• {smallcaps('Payment: UPI / USDT / PayPal')}\n"
                    f"└─• {smallcaps('Get key after payment')}\n\n"
                    f"🔄 {smallcaps('HAVE A KEY?')}\n"
                    f"└─ {smallcaps('Use')} /redeem [your_key]\n\n"
                    f"🎟️ {smallcaps('WANT A TRIAL?')}\n"
                    f"└─ {smallcaps(f'Contact reseller for {config.TRIAL_DURATION_HOURS} hour trial key')}\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Price command error: {e}")
            await update.message.reply_text("❌ Error loading pricing information. Please try again later.")
    
    async def myinfo_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        
        # Check if user is blocked
        if is_user_blocked(user_id):
            blocked_info = db.db.blocked_users.find_one({"user_id": user_id})
            reason = blocked_info.get('reason', 'No reason') if blocked_info else 'No reason'
            await update.message.reply_text(
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                f"     {heading('YOU ARE BLOCKED')}\n"
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                f"│    {smallcaps('from using this bot!')}\n"
                f"│\n"
                f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            return
        
        try:
            user = db.get_user(user_id)
            
            if not user:
                await update.message.reply_text("❌ User not found.")
                return
            
            if user.get("approved"):
                expires_at = user.get("expires_at")
                if expires_at:
                    expires_at = make_aware(expires_at)
                    days_left = (expires_at - get_current_time()).days
                    hours_left = int((expires_at - get_current_time()).seconds / 3600)
                    expires_str = f"{days_left} days, {hours_left} hours" if days_left >= 0 else "Expired"
                else:
                    expires_str = "Never"
                
                from handlers.attack import get_user_active_attack_count, format_attack_slots
                active_count = get_user_active_attack_count(user_id)
                max_per_user = config.MAX_CONCURRENT_ATTACKS_PER_USER
                slot_display = format_attack_slots(active_count, max_per_user)
                can_use_personal = "✅ Yes" if user.get('can_use_personal', False) else "❌ No"
                is_trial = "🎟️ Yes" if user.get('is_trial', False) else "💎 No"
                
                message = format_text(
                    f"📋━━━━━━━━━━━━━━━━━━━━━━━📋\n"
                    f"     {heading('ACCOUNT INFORMATION')}\n"
                    f"📋━━━━━━━━━━━━━━━━━━━━━━━📋\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🆔 {smallcaps('USER ID')}: {smallcaps(str(user['user_id']))}\n"
                    f"│ 👤 {smallcaps('USERNAME')}: @{user.get('username', 'N/A')}\n"
                    f"│ ✅ {smallcaps('STATUS')}: {smallcaps('APPROVED')}\n"
                    f"│ 🎟️ {smallcaps('TRIAL')}: {smallcaps(is_trial)}\n"
                    f"│ 👑 {smallcaps('RESELLER')}: {smallcaps('Yes' if user.get('is_reseller', False) else 'No')}\n"
                    f"│ 🔓 {smallcaps('PERSONAL USE')}: {smallcaps(can_use_personal)}\n"
                    f"│ 📅 {smallcaps('APPROVED ON')}: {smallcaps(user.get('approved_at').strftime('%Y-%m-%d') if user.get('approved_at') else 'N/A')}\n"
                    f"│ ⏰ {smallcaps('EXPIRES IN')}: {smallcaps(expires_str)}\n"
                    f"│ 📊 {smallcaps('TOTAL ATTACKS')}: {smallcaps(str(user.get('total_attacks', 0)))}\n"
                    f"│ 🎮 {smallcaps('MAX CONCURRENT')}: {smallcaps(str(max_per_user))}\n"
                    f"│ 🔄 {smallcaps('CURRENT ACTIVE')}: {smallcaps(str(active_count))}\n"
                    f"└─────────────────────────┘\n\n"
                    f"🎮 {smallcaps('ATTACK SLOTS')}:\n{slot_display}\n"
                    f"⚠️ {smallcaps(f'You can run {max_per_user} attacks simultaneously!')}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            else:
                trial_attacks_used = user.get("trial_attacks_used", 0)
                trial_completed = user.get("trial_completed", False)
                trial_limit = config.TRIAL_ATTACKS_LIMIT
                remaining = trial_limit - trial_attacks_used
                
                message = format_text(
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                    f"     {heading('ACCOUNT NOT APPROVED')}\n"
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🆔 {smallcaps('USER ID')}: {smallcaps(str(user['user_id']))}\n"
                    f"│ 👤 {smallcaps('USERNAME')}: @{user.get('username', 'N/A')}\n"
                    f"│ 📅 {smallcaps('MEMBER SINCE')}: {smallcaps(user.get('created_at').strftime('%Y-%m-%d') if user.get('created_at') else 'N/A')}\n"
                    f"└─────────────────────────┘\n\n"
                )
                
                if not trial_completed and remaining > 0:
                    message += format_text(
                        f"🎟️ {smallcaps('FREE TRIAL STATUS')}:\n"
                        f"├─ {smallcaps(f'FREE ATTACKS USED: {trial_attacks_used}/{trial_limit}')}\n"
                        f"├─ {smallcaps(f'FREE ATTACKS LEFT: {remaining}')}\n"
                        f"└─ {smallcaps(f'Each attack lasts up to {config.MAX_ATTACK_DURATION}s')}\n\n"
                        f"💡 {smallcaps('AFTER TRIAL')}:\n"
                        f"├─• /price - {smallcaps('View pricing plans')}\n"
                        f"├─• /redeem [key] - {smallcaps('Use a paid key')}\n"
                        f"└─• {smallcaps('Contact administrator')}\n\n"
                    )
                elif trial_completed:
                    message += format_text(
                        f"❌ {smallcaps('FREE TRIAL COMPLETED!')}\n"
                        f"├─ {smallcaps(f'Used: {trial_attacks_used}/{trial_limit} attacks')}\n"
                        f"└─ {smallcaps('Purchase to continue!')}\n\n"
                        f"💡 {smallcaps('TO ACTIVATE')}:\n"
                        f"├─• /redeem [key] - {smallcaps('if you have a key')}\n"
                        f"├─• /price - {smallcaps('to view plans')}\n"
                        f"└─• {smallcaps('Contact administrator')}\n\n"
                    )
                else:
                    message += format_text(
                        f"💡 {smallcaps('TO ACTIVATE')}:\n"
                        f"├─• /redeem [key] - {smallcaps('if you have a key')}\n"
                        f"├─• /price - {smallcaps('to view plans')}\n"
                        f"└─• {smallcaps('Contact administrator')}\n\n"
                    )
                
                message += format_text(
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Myinfo command error: {e}")
            await update.message.reply_text("❌ Error retrieving user information.")
    
    async def mystats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        
        # Check if user is blocked
        if is_user_blocked(user_id):
            blocked_info = db.db.blocked_users.find_one({"user_id": user_id})
            reason = blocked_info.get('reason', 'No reason') if blocked_info else 'No reason'
            await update.message.reply_text(
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                f"     {heading('YOU ARE BLOCKED')}\n"
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                f"│    {smallcaps('from using this bot!')}\n"
                f"│\n"
                f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            return
        
        # Check if user is approved
        user_data = db.get_user(user_id)
        is_approved = user_data and user_data.get("approved", False)
        
        if not is_approved:
            await update.message.reply_text("❌ You are not approved to use this bot.")
            return
        
        stats = db.get_user_attack_stats(user_id)
        success_rate = (stats['successful']/stats['total']*100 if stats['total'] > 0 else 0)
        
        message = format_text(
            f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n"
            f"     {heading('ATTACK STATISTICS')}\n"
            f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 🎯 {smallcaps('TOTAL')}: {smallcaps(str(stats['total']))}\n"
            f"│ ✅ {smallcaps('SUCCESSFUL')}: {smallcaps(str(stats['successful']))}\n"
            f"│ ❌ {smallcaps('FAILED')}: {smallcaps(str(stats['failed']))}\n"
            f"│ 📈 {smallcaps('SUCCESS RATE')}: {smallcaps(f'{success_rate:.1f}%')}\n"
            f"└─────────────────────────┘\n\n"
        )
        
        if stats['recent']:
            message += f"🕐 {smallcaps('RECENT ATTACKS')}:\n"
            for attack in stats['recent'][:5]:
                status_icon = "✅" if attack['status'] == "success" else "❌"
                if attack.get('timestamp'):
                    timestamp = make_aware(attack['timestamp'])
                    time_ago = (get_current_time() - timestamp).seconds // 60
                    message += f"├─ {status_icon} {attack['ip']}:{attack['port']} - {attack['duration']}s - {time_ago}m ago\n"
            message += "└─\n"
        
        message += format_text(
            f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
        )
        
        await update.message.reply_text(message)
    
    async def blocked_ports_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        
        # Check if user is blocked
        if is_user_blocked(user_id):
            blocked_info = db.db.blocked_users.find_one({"user_id": user_id})
            reason = blocked_info.get('reason', 'No reason') if blocked_info else 'No reason'
            await update.message.reply_text(
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                f"     {heading('YOU ARE BLOCKED')}\n"
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                f"│    {smallcaps('from using this bot!')}\n"
                f"│\n"
                f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            return
        
        blocked_ports_str = get_blocked_ports_list()
        message = format_text(
            f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
            f"     {heading('BLOCKED PORTS')}\n"
            f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
            f"┌─────────────────────────┐\n"
            f"│ 🚫 {smallcaps('BLOCKED PORTS')}:\n"
            f"│   {smallcaps(blocked_ports_str)}\n"
            f"│\n"
            f"│ 📊 {smallcaps('TOTAL')}: {smallcaps(str(len(config.BLOCKED_PORTS)))} {smallcaps('PORTS')}\n"
            f"│ ✅ {smallcaps('ALLOWED')}: {smallcaps('1-65535')}\n"
            f"└─────────────────────────┘\n\n"
            f"💡 {smallcaps('TIP')}: {smallcaps('Use common ports like 80, 8080, 25565')}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
        )
        await update.message.reply_text(message)
    
    async def redeem_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        
        # Check if user is blocked
        if is_user_blocked(user_id):
            blocked_info = db.db.blocked_users.find_one({"user_id": user_id})
            reason = blocked_info.get('reason', 'No reason') if blocked_info else 'No reason'
            await update.message.reply_text(
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                f"     {heading('YOU ARE BLOCKED')}\n"
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                f"│    {smallcaps('from using this bot!')}\n"
                f"│\n"
                f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            return
        
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    "❌ Usage: /redeem <key>\n\n"
                    "Example: /redeem ABC123XYZ\n"
                    "Example: /redeem TRIAL_ABC12345\n\n"
                    "This will activate your account with the specified key."
                )
                return
            
            key = context.args[0].upper()
            username = update.effective_user.username
            
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n"
                    f"     {heading('PROCESSING KEY...')}\n"
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n\n"
                    f"🔑 {smallcaps('Key')}: `{key}`\n"
                    f"👤 {smallcaps('User')}: @{username or user_id}\n\n"
                    f"⏳ {smallcaps('Please wait...')}"
                )
            )
            
            # Check if already approved
            user_data = db.get_user(user_id)
            if user_data and user_data.get("approved", False):
                expires_at = user_data.get("expires_at")
                if expires_at:
                    expires_at = make_aware(expires_at)
                    if expires_at > get_current_time():
                        days_left = (expires_at - get_current_time()).days
                        await processing_msg.edit_text(
                            format_text(
                                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                                f"     {heading('ACCOUNT ALREADY ACTIVE')}\n"
                                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                                f"📅 {smallcaps('Expires in')}: {smallcaps(str(days_left))} {smallcaps('days')}\n"
                                f"{smallcaps('You dont need to redeem a key.')}"
                            )
                        )
                        return
            
            result = db.redeem_key(key, user_id, username)
            
            if result.get("success"):
                days = result.get("days")
                created_by = result.get("created_by")
                is_trial = result.get("is_trial", False)
                
                user = db.get_user(user_id)
                expires_at = user.get("expires_at")
                expires_str = expires_at.strftime('%Y-%m-%d %H:%M:%S UTC') if expires_at else 'N/A'
                
                if is_trial:
                    message = format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('🎉 TRIAL KEY REDEEMED SUCCESSFULLY 🎉')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🔑 {smallcaps('KEY')}: `{key}`\n"
                        f"│ ⏰ {smallcaps('VALIDITY')}: {smallcaps(str(config.TRIAL_DURATION_HOURS))} {smallcaps('HOURS')}\n"
                        f"│ 📅 {smallcaps('EXPIRES ON')}: `{smallcaps(expires_str)}`\n"
                        f"│ 👤 {smallcaps('APPROVED BY')}: `{smallcaps(created_by)}`\n"
                        f"│ 🎟️ {smallcaps('TYPE')}: {smallcaps('TRIAL ACCESS')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"🎉 {vip('CONGRATULATIONS!')} {smallcaps('Your trial account is now active.')}\n\n"
                        f"📱 {smallcaps('AVAILABLE COMMANDS')}:\n"
                        f"├─🔹 /attack ip port duration - {smallcaps('Launch attack')}\n"
                        f"├─🔹 /myinfo - {smallcaps('View account info')}\n"
                        f"├─🔹 /myattacks - {smallcaps('Check active attacks')}\n"
                        f"├─🔹 /price - {smallcaps('View pricing plans')}\n"
                        f"└─🔹 /help - {smallcaps('Show all commands')}\n\n"
                        f"⚠️ {smallcaps(f'You can run up to {config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!')}\n"
                        f"💡 {smallcaps('Upgrade to paid key for longer access!')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                else:
                    message = format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('🎉 KEY REDEEMED SUCCESSFULLY 🎉')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🔑 {smallcaps('KEY')}: `{key}`\n"
                        f"│ 📅 {smallcaps('DAYS')}: `{smallcaps(str(days))}`\n"
                        f"│ 📅 {smallcaps('EXPIRES ON')}: `{smallcaps(expires_str)}`\n"
                        f"│ 👤 {smallcaps('APPROVED BY')}: `{smallcaps(created_by)}`\n"
                        f"└─────────────────────────┘\n\n"
                        f"🎉 {vip('CONGRATULATIONS!')} {smallcaps('Your account is now active.')}\n\n"
                        f"📱 {smallcaps('AVAILABLE COMMANDS')}:\n"
                        f"├─🔹 /attack ip port duration - {smallcaps('Launch attack')}\n"
                        f"├─🔹 /myinfo - {smallcaps('View account info')}\n"
                        f"├─🔹 /myattacks - {smallcaps('Check active attacks')}\n"
                        f"├─🔹 /price - {smallcaps('View pricing plans')}\n"
                        f"└─🔹 /help - {smallcaps('Show all commands')}\n\n"
                        f"⚠️ {smallcaps(f'You can run up to {config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                await processing_msg.edit_text(message)
            else:
                error = result.get("error", "Unknown error")
                message = format_text(
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                    f"     {heading('❌ KEY REDEMPTION FAILED ❌')}\n"
                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🔑 {smallcaps('KEY')}: `{key}`\n"
                    f"│ ⚠️ {smallcaps('ERROR')}: `{smallcaps(error)}`\n"
                    f"└─────────────────────────┘\n\n"
                    f"🔍 {smallcaps('POSSIBLE REASONS')}:\n"
                    f"├─• {smallcaps('Invalid key')}\n"
                    f"├─• {smallcaps('Key already used')}\n"
                    f"├─• {smallcaps('Key has expired')}\n"
                    f"└─• {smallcaps('Your account is already active')}\n\n"
                    f"💡 {smallcaps('Contact the administrator for a new key.')}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                await processing_msg.edit_text(message)
        except Exception as e:
            logger.error(f"Redeem error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # ==================== API KEY MANAGEMENT COMMANDS (ADMIN ONLY) ====================
    
    async def apikey_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Generate API key - /apikey <owner> [concurrent] [max_dur] [min_dur] [expiry_hours] [rate]"""
        user_id = update.effective_user.id
        
        # Check admin/master owner access
        if user_id not in config.ADMIN_IDS and user_id != config.MASTER_OWNER_ID:
            await update.message.reply_text("❌ You are not authorized to generate API keys!")
            return
        
        args = context.args
        if len(args) < 1:
            await update.message.reply_text(
                "❌ **Usage:** `/apikey <owner> [concurrent] [max_duration] [min_duration] [expiry_hours] [rate]`\n\n"
                "**Examples:**\n"
                "• `/apikey rahul` - Basic key (1 concurrent, 240s max, 30s min, 24h expiry, 10/hr)\n"
                "• `/apikey john 2 180 60 72 20` - Premium key\n\n"
                "**Parameters:**\n"
                "• `owner` - Username or ID (required)\n"
                "• `concurrent` - Max concurrent attacks (default: 1)\n"
                "• `max_duration` - Max attack duration in seconds (default: 240)\n"
                "• `min_duration` - Min attack duration in seconds (default: 30)\n"
                "• `expiry_hours` - Key expiry in hours (default: 24)\n"
                "• `rate` - Max attacks per hour (default: 10)",
                parse_mode='Markdown'
            )
            return
        
        owner = args[0]
        concurrent = int(args[1]) if len(args) > 1 else 1
        max_duration = int(args[2]) if len(args) > 2 else config.MAX_ATTACK_DURATION
        min_duration = int(args[3]) if len(args) > 3 else config.MIN_ATTACK_DURATION
        expiry_hours = int(args[4]) if len(args) > 4 else 24
        rate = int(args[5]) if len(args) > 5 else 10
        
        # Import key manager
        from key_manager_mongo import KeyManager
        key_manager = KeyManager()
        
        result = key_manager.generate_key(
            owner=owner,
            max_concurrent=concurrent,
            max_duration=max_duration,
            min_duration=min_duration,
            expires_in_hours=expiry_hours,
            max_attacks_per_hour=rate
        )
        
        if result.get("success"):
            message = (
                f"✅ **API KEY GENERATED!**\n\n"
                f"🔑 **Key:** `{result['key']}`\n"
                f"👤 **Owner:** `{owner}`\n"
                f"⚡ **Concurrent:** {concurrent}\n"
                f"⏱️ **Duration:** {min_duration}-{max_duration}s\n"
                f"⏰ **Expires:** {result['expires_at'].strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"📊 **Rate:** {rate}/hour\n\n"
                f"📝 **Give this to user:**\n"
                f"```\nAPI_URL=https://YOUR_NGROK_URL.ngrok-free.app\nAPI_KEY={result['key']}\n```"
            )
            await update.message.reply_text(message, parse_mode='Markdown')
        else:
            await update.message.reply_text(f"❌ Failed: {result.get('error', 'Unknown error')}")
    
    async def apilist_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """List all API keys - /apilist"""
        user_id = update.effective_user.id
        
        if user_id not in config.ADMIN_IDS and user_id != config.MASTER_OWNER_ID:
            await update.message.reply_text("❌ You are not authorized!")
            return
        
        from key_manager_mongo import KeyManager
        key_manager = KeyManager()
        keys = key_manager.list_all_keys()
        
        if not keys:
            await update.message.reply_text("📭 No API keys found in database.")
            return
        
        message = "🔑 **API KEYS LIST**\n\n"
        active_count = 0
        expired_count = 0
        
        for key in keys[:20]:
            is_expired = key.get('is_expired', False)
            is_active = key.get('is_active', True)
            
            if is_active and not is_expired:
                status = "✅"
                active_count += 1
            else:
                status = "❌"
                expired_count += 1
            
            key_short = key['key_string'][:25]
            owner = key.get('owner', 'N/A')[:12]
            expires = key['expires_at'][:10] if key.get('expires_at') else 'No expiry'
            message += f"{status} `{key_short}...` - {owner} ({expires})\n"
        
        if len(keys) > 20:
            message += f"\n... and {len(keys) - 20} more keys"
        
        message += f"\n\n📊 **Stats:** {active_count} active, {expired_count} expired, {len(keys)} total"
        
        await update.message.reply_text(message, parse_mode='Markdown')
    
    async def apiinfo_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Get API key info - /apiinfo <key>"""
        user_id = update.effective_user.id
        
        if user_id not in config.ADMIN_IDS and user_id != config.MASTER_OWNER_ID:
            await update.message.reply_text("❌ You are not authorized!")
            return
        
        if not context.args:
            await update.message.reply_text("❌ Usage: `/apiinfo <api_key>`", parse_mode='Markdown')
            return
        
        from key_manager_mongo import KeyManager
        key_manager = KeyManager()
        
        key_string = context.args[0]
        info = key_manager.get_key_info(key_string)
        
        if info:
            message = (
                f"📊 **API KEY INFORMATION**\n\n"
                f"🔑 **Key:** `{info['key_string']}`\n"
                f"👤 **Owner:** {info.get('owner', 'N/A')}\n"
                f"📅 **Created:** {info.get('created_at', 'N/A')[:19]}\n"
                f"⏰ **Expires:** {info.get('expires_at', 'N/A')[:19]}\n"
                f"✅ **Active:** {info.get('is_active', True)}\n"
                f"⚡ **Max Concurrent:** {info.get('max_concurrent', 1)}\n"
                f"⏱️ **Min Duration:** {info.get('min_duration', 30)}s\n"
                f"⏱️ **Max Duration:** {info.get('max_duration', 240)}s\n"
                f"📊 **Rate Limit:** {info.get('max_attacks_per_hour', 10)}/hour\n"
                f"🎯 **Attacks Used:** {info.get('total_attacks_used', 0)}"
            )
            await update.message.reply_text(message, parse_mode='Markdown')
        else:
            await update.message.reply_text("❌ API key not found!")
    
    async def apirevoke_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Revoke an API key - /apirevoke <key>"""
        user_id = update.effective_user.id
        
        if user_id not in config.ADMIN_IDS and user_id != config.MASTER_OWNER_ID:
            await update.message.reply_text("❌ You are not authorized!")
            return
        
        if not context.args:
            await update.message.reply_text("❌ Usage: `/apirevoke <api_key>`", parse_mode='Markdown')
            return
        
        from key_manager_mongo import KeyManager
        key_manager = KeyManager()
        
        key_string = context.args[0]
        if key_manager.deactivate_key(key_string):
            await update.message.reply_text(f"✅ API key revoked successfully!\n\n`{key_string[:30]}...`", parse_mode='Markdown')
        else:
            await update.message.reply_text("❌ API key not found!")
    
    async def apiextend_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Extend API key expiry - /apiextend <key> <hours>"""
        user_id = update.effective_user.id
        
        if user_id not in config.ADMIN_IDS and user_id != config.MASTER_OWNER_ID:
            await update.message.reply_text("❌ You are not authorized!")
            return
        
        if len(context.args) < 2:
            await update.message.reply_text("❌ Usage: `/apiextend <api_key> <hours>`", parse_mode='Markdown')
            return
        
        from key_manager_mongo import KeyManager
        key_manager = KeyManager()
        
        key_string = context.args[0]
        hours = int(context.args[1])
        
        if key_manager.extend_key(key_string, hours):
            await update.message.reply_text(f"✅ API key extended by {hours} hours!", parse_mode='Markdown')
        else:
            await update.message.reply_text("❌ API key not found!")
    
    async def apistats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """API key system statistics - /apistats"""
        user_id = update.effective_user.id
        
        if user_id not in config.ADMIN_IDS and user_id != config.MASTER_OWNER_ID:
            await update.message.reply_text("❌ You are not authorized!")
            return
        
        from key_manager_mongo import KeyManager
        key_manager = KeyManager()
        stats = key_manager.get_stats()
        
        message = (
            f"📊 **API KEY SYSTEM STATISTICS**\n\n"
            f"🔑 **Total Keys:** {stats['total_keys']}\n"
            f"✅ **Active Keys:** {stats['active_keys']}\n"
            f"❌ **Expired Keys:** {stats['expired_keys']}\n"
            f"🎯 **Total Attacks:** {stats['total_attacks']}\n"
        )
        
        await update.message.reply_text(message, parse_mode='Markdown')
    
    # ==================== REGISTER ALL HANDLERS ====================
    
    # User commands
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("price", price_command))
    application.add_handler(CommandHandler("myinfo", myinfo_command))
    application.add_handler(CommandHandler("mystats", mystats_command))
    application.add_handler(CommandHandler("blockedports", blocked_ports_user_command))
    application.add_handler(CommandHandler("redeem", redeem_command))
    
    # API Key Management commands (Admin/Owner only)
    application.add_handler(CommandHandler("apikey", apikey_command))
    application.add_handler(CommandHandler("apilist", apilist_command))
    application.add_handler(CommandHandler("apiinfo", apiinfo_command))
    application.add_handler(CommandHandler("apirevoke", apirevoke_command))
    application.add_handler(CommandHandler("apiextend", apiextend_command))
    application.add_handler(CommandHandler("apistats", apistats_command))