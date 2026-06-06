import logging
import random
import string
from datetime import datetime, timedelta
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler

from utils.decorators import admin_required, reseller_or_admin_required
from utils.fonts import heading, smallcaps, vip, format_text

logger = logging.getLogger(__name__)

def register_referral_handlers(application, db, config):
    """Register all referral commands"""
    
    # Generate random referral code
    def generate_referral_code(length: int = 8) -> str:
        characters = string.ascii_uppercase + string.digits
        return ''.join(random.choices(characters, k=length))
    
    @admin_required
    async def creferral_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Create referral code with balance and expiry"""
        try:
            if len(context.args) < 3:
                await update.message.reply_text(
                    format_text(
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                        f"     {heading('CREATE REFERRAL CODE')}\n"
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                        f"❌ {smallcaps('Usage')}: /creferral <balance> <max_uses> <expiry_days>\n\n"
                        f"{smallcaps('Example')}: /creferral 100 10 30\n\n"
                        f"📝 {smallcaps('Parameters')}:\n"
                        f"├─• {smallcaps('balance')} - {smallcaps('Amount to add when redeemed (₹)')}\n"
                        f"├─• {smallcaps('max_uses')} - {smallcaps('Maximum times code can be used (1-100)')}\n"
                        f"└─• {smallcaps('expiry_days')} - {smallcaps('Code expiry in days (1-365)')}\n\n"
                        f"💡 {smallcaps('After expiry')}:\n"
                        f"├─• {smallcaps('Code becomes invalid')}\n"
                        f"└─• {smallcaps('Users who redeemed will lose reseller access')}\n\n"
                        f"⚠️ {smallcaps('Only admins can use this!')}"
                    )
                )
                return
            
            balance = float(context.args[0])
            max_uses = int(context.args[1])
            expiry_days = int(context.args[2])
            
            if balance <= 0:
                await update.message.reply_text("❌ Balance must be greater than 0")
                return
            
            if max_uses < 1 or max_uses > 100:
                await update.message.reply_text("❌ Max uses must be between 1 and 100")
                return
            
            if expiry_days < 1 or expiry_days > 365:
                await update.message.reply_text("❌ Expiry days must be between 1 and 365")
                return
            
            # Generate unique code
            code = generate_referral_code()
            while db.db.referral_codes.find_one({"code": code}):
                code = generate_referral_code()
            
            from database import get_current_time
            created_at = get_current_time()
            expires_at = created_at + timedelta(days=expiry_days)
            
            referral_data = {
                "code": code,
                "balance": balance,
                "max_uses": max_uses,
                "used_count": 0,
                "expiry_days": expiry_days,
                "created_by": update.effective_user.id,
                "created_by_name": update.effective_user.username or str(update.effective_user.id),
                "created_at": created_at,
                "expires_at": expires_at,
                "is_active": True,
                "users_redeemed": []
            }
            
            db.db.referral_codes.insert_one(referral_data)
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('REFERRAL CODE CREATED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🎟️ {smallcaps('CODE')}: `{code}`\n"
                f"│ 💰 {smallcaps('BALANCE')}: {vip(f'₹{balance}')}\n"
                f"│ 🔄 {smallcaps('MAX USES')}: {smallcaps(str(max_uses))}\n"
                f"│ ⏰ {smallcaps('EXPIRY')}: {smallcaps(str(expiry_days))} {smallcaps('DAYS')}\n"
                f"│ 📅 {smallcaps('EXPIRES ON')}: {smallcaps(expires_at.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"│ 👤 {smallcaps('CREATED BY')}: @{referral_data['created_by_name']}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('Users can redeem using')}: /referral {code}\n"
                f"⚠️ {smallcaps('After expiry, users will lose reseller access!')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except ValueError:
            await update.message.reply_text("❌ Invalid balance, max uses or expiry days")
        except Exception as e:
            logger.error(f"Creferral error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    async def referral_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Redeem referral code"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                        f"     {heading('REDEEM REFERRAL CODE')}\n"
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                        f"❌ {smallcaps('Usage')}: /referral <code>\n\n"
                        f"{smallcaps('Example')}: /referral ABC123XYZ\n\n"
                        f"📝 {smallcaps('You will get reseller access with balance!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            code = context.args[0].upper()
            user_id = update.effective_user.id
            username = update.effective_user.username or str(user_id)
            
            # Check if user is blocked
            blocked = db.db.blocked_users.find_one({"user_id": user_id})
            if blocked:
                reason = blocked.get('reason', 'No reason')
                await update.message.reply_text(
                    format_text(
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
                )
                return
            
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄 {smallcaps('Redeeming code')}: `{code}`\n⏳ {smallcaps('Please wait...')}"
                )
            )
            
            # Find referral code
            referral = db.db.referral_codes.find_one({"code": code})
            
            if not referral:
                await processing_msg.edit_text("❌ Invalid referral code!")
                return
            
            if not referral.get("is_active", True):
                await processing_msg.edit_text("❌ This referral code is no longer active!")
                return
            
            from database import get_current_time, make_aware
            current_time = get_current_time()
            
            # Check expiry
            expires_at = referral.get("expires_at")
            if expires_at:
                expires_at = make_aware(expires_at)
                if expires_at <= current_time:
                    await processing_msg.edit_text("❌ This referral code has expired!")
                    return
            
            # Check max uses
            used_count = referral.get("used_count", 0)
            max_uses = referral.get("max_uses", 1)
            
            if used_count >= max_uses:
                await processing_msg.edit_text(f"❌ This referral code has already been used {max_uses} times!")
                return
            
            # Check if user already redeemed this code
            users_redeemed = referral.get("users_redeemed", [])
            existing = next((u for u in users_redeemed if u.get("user_id") == user_id), None)
            if existing:
                await processing_msg.edit_text("❌ You have already redeemed this referral code!")
                return
            
            # Check if user is already a reseller
            if db.is_reseller(user_id):
                await processing_msg.edit_text("❌ You are already a reseller! Cannot redeem referral code.")
                return
            
            # Get reseller expiry days from referral code expiry
            reseller_expiry_days = referral.get("expiry_days", 30)
            balance = referral.get("balance", 0)
            
            # Add as reseller
            if db.add_reseller(user_id, username, referral.get("created_by")):
                # Add balance
                if balance > 0:
                    db.add_reseller_balance(user_id, balance)
                    db.log_reseller_transaction(user_id, "referral", balance, f"Referral code {code} redeemed")
                
                # Set reseller expiry based on referral code expiry
                db.set_reseller_expiry(user_id, reseller_expiry_days)
                
                # Update referral code usage with user info
                db.db.referral_codes.update_one(
                    {"code": code},
                    {
                        "$inc": {"used_count": 1},
                        "$push": {
                            "users_redeemed": {
                                "user_id": user_id,
                                "username": username,
                                "redeemed_at": current_time,
                                "reseller_expiry": get_current_time() + timedelta(days=reseller_expiry_days)
                            }
                        },
                        "$set": {"updated_at": current_time}
                    }
                )
                
                # Notify the creator
                creator_id = referral.get("created_by")
                if creator_id:
                    try:
                        await context.bot.send_message(
                            creator_id,
                            format_text(
                                f"🎉━━━━━━━━━━━━━━━━━━━━━━━🎉\n"
                                f"     {heading('REFERRAL CODE REDEEMED')}\n"
                                f"🎉━━━━━━━━━━━━━━━━━━━━━━━🎉\n\n"
                                f"┌─────────────────────────┐\n"
                                f"│ 🎟️ {smallcaps('CODE')}: `{code}`\n"
                                f"│ 👤 {smallcaps('REDEEMED BY')}: @{username}\n"
                                f"│ 📊 {smallcaps('USED')}: {used_count + 1}/{max_uses}\n"
                                f"│ 💰 {smallcaps('BALANCE ADDED')}: {vip(f'₹{balance}')}\n"
                                f"│ ⏰ {smallcaps('RESELLER EXPIRY')}: {smallcaps(str(reseller_expiry_days))} {smallcaps('DAYS')}\n"
                                f"└─────────────────────────┘\n\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                            )
                        )
                    except:
                        pass
                
                reseller_expires_at = get_current_time() + timedelta(days=reseller_expiry_days)
                
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('REFERRAL CODE REDEEMED')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🎉 {smallcaps('Congratulations!')}\n"
                    f"│ {smallcaps('You are now a RESELLER!')}\n"
                    f"│\n"
                    f"│ 💰 {smallcaps('Balance Added')}: {vip(f'₹{balance}')}\n"
                    f"│ 📅 {smallcaps('Account Expires')}: {smallcaps(reseller_expires_at.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                    f"│ 🎟️ {smallcaps('Code')}: `{code}`\n"
                    f"└─────────────────────────┘\n\n"
                    f"📱 {smallcaps('RESELLER COMMANDS')}:\n"
                    f"├─🔹 /genkey <days> - {smallcaps('Generate keys')}\n"
                    f"├─🔹 /mybalance - {smallcaps('Check balance')}\n"
                    f"├─🔹 /trial <count> - {smallcaps('Generate trial keys')}\n"
                    f"└─🔹 /keys - {smallcaps('View your keys')}\n\n"
                    f"⚠️ {smallcaps(f'Your reseller access will expire after {reseller_expiry_days} days!')}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                await processing_msg.edit_text(message)
            else:
                await processing_msg.edit_text("❌ Failed to add as reseller. Please try again.")
                
        except Exception as e:
            logger.error(f"Referral error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def referrallist_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """List all referral codes"""
        try:
            referrals = list(db.db.referral_codes.find().sort("created_at", -1))
            
            if not referrals:
                await update.message.reply_text(
                    format_text(
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                        f"     {heading('NO REFERRAL CODES')}\n"
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                        f"{smallcaps('No referral codes found.')}\n\n"
                        f"{smallcaps('Use')} /creferral {smallcaps('to create one!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            from database import get_current_time, make_aware
            current_time = get_current_time()
            
            message = format_text(
                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                f"     {heading('REFERRAL CODES LIST')}\n"
                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                f"📊 {smallcaps('Total')}: {smallcaps(str(len(referrals)))}\n\n"
            )
            
            for idx, ref in enumerate(referrals[:20], 1):
                code = ref.get('code')
                balance = ref.get('balance', 0)
                used_count = ref.get('used_count', 0)
                max_uses = ref.get('max_uses', 1)
                created_by = ref.get('created_by_name', ref.get('created_by'))
                expiry_days = ref.get('expiry_days', 30)
                
                # Check expiry
                expires_at = ref.get('expires_at')
                is_expired = False
                if expires_at:
                    expires_at = make_aware(expires_at)
                    if expires_at <= current_time:
                        is_expired = True
                
                if not ref.get('is_active', True) or is_expired:
                    status = "🔴 EXPIRED"
                elif used_count >= max_uses:
                    status = "🔴 USED UP"
                else:
                    status = f"🟢 ACTIVE ({used_count}/{max_uses})"
                
                # Get redeemed users count
                users_redeemed = ref.get('users_redeemed', [])
                redeemed_users_list = ""
                if users_redeemed:
                    for u in users_redeemed[:3]:
                        redeemed_users_list += f"\n      └─👤 @{u.get('username', u.get('user_id'))}"
                    if len(users_redeemed) > 3:
                        redeemed_users_list += f"\n      └─*{smallcaps('And')} {len(users_redeemed) - 3} {smallcaps('more...')}*"
                
                message += (
                    f"{idx}. 🎟️ `{code}`\n"
                    f"   ├─💰 {smallcaps('Balance')}: {vip(f'₹{balance}')}\n"
                    f"   ├─⏰ {smallcaps('Expiry')}: {smallcaps(str(expiry_days))} {smallcaps('days')}\n"
                    f"   ├─📊 {smallcaps('Status')}: {smallcaps(status)}\n"
                    f"   ├─👤 {smallcaps('Created by')}: @{created_by}\n"
                    f"   └─👥 {smallcaps('Redeemed by')}: {len(users_redeemed)} {smallcaps('users')}{redeemed_users_list}\n\n"
                )
            
            if len(referrals) > 20:
                message += f"\n*{smallcaps('And')} {len(referrals) - 20} {smallcaps('more codes...')}*"
            
            message += format_text(
                f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 {smallcaps('Use')} /creferral {smallcaps('to create new codes!')}\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Referrallist error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def referralstats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """View referral statistics"""
        try:
            from database import get_current_time, make_aware
            current_time = get_current_time()
            
            # Get all referrals
            total_codes = db.db.referral_codes.count_documents({})
            active_codes = db.db.referral_codes.count_documents({
                "is_active": True,
                "expires_at": {"$gt": current_time}
            })
            total_redeems = db.db.referral_codes.aggregate([
                {"$group": {"_id": None, "total": {"$sum": "$used_count"}}}
            ])
            total_redeems = list(total_redeems)[0]['total'] if total_redeems else 0
            
            # Get total balance given
            total_balance = db.db.referral_codes.aggregate([
                {"$group": {"_id": None, "total": {"$sum": {"$multiply": ["$balance", "$used_count"]}}}}
            ])
            total_balance = list(total_balance)[0]['total'] if total_balance else 0
            
            # Get users who became resellers via referral
            all_users = db.get_all_users()
            referral_resellers = 0
            for user in all_users:
                if user.get('is_reseller', False):
                    transactions = db.get_reseller_transactions(user['user_id'], 1)
                    for t in transactions:
                        if t.get('type') == 'referral':
                            referral_resellers += 1
                            break
            
            # Get expired referral resellers
            expired_referral_resellers = 0
            for code in db.db.referral_codes.find():
                if code.get('expires_at') and make_aware(code['expires_at']) <= current_time:
                    expired_referral_resellers += code.get('used_count', 0)
            
            message = format_text(
                f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n"
                f"     {heading('REFERRAL STATISTICS')}\n"
                f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🎟️ {smallcaps('TOTAL CODES')}: {smallcaps(str(total_codes))}\n"
                f"│ 🟢 {smallcaps('ACTIVE CODES')}: {smallcaps(str(active_codes))}\n"
                f"│ 🔄 {smallcaps('TOTAL REDEEMS')}: {smallcaps(str(total_redeems))}\n"
                f"│ 💰 {smallcaps('TOTAL BALANCE GIVEN')}: {vip(f'₹{total_balance}')}\n"
                f"│ 👥 {smallcaps('ACTIVE RESELLERS')}: {smallcaps(str(referral_resellers))}\n"
                f"│ ⏰ {smallcaps('EXPIRED ACCESS')}: {smallcaps(str(expired_referral_resellers))}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 {smallcaps('Commands')}:\n"
                f"├─ /creferral <balance> <max_uses> <expiry_days> - {smallcaps('Create code')}\n"
                f"├─ /referral <code> - {smallcaps('Redeem code')}\n"
                f"├─ /referrallist - {smallcaps('List all codes')}\n"
                f"└─ /checkrefexpiry - {smallcaps('Check and revoke expired referrals')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Referralstats error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def deleterefcode_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Delete a referral code and revoke access for users who redeemed it"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /deleterefcode <code>")
                return
            
            code = context.args[0].upper()
            
            # Find the referral code
            referral = db.db.referral_codes.find_one({"code": code})
            
            if not referral:
                await update.message.reply_text("❌ Referral code not found!")
                return
            
            # Revoke reseller access for all users who redeemed this code
            users_redeemed = referral.get('users_redeemed', [])
            revoked_count = 0
            
            for user_info in users_redeemed:
                user_id = user_info.get('user_id')
                if user_id and db.is_reseller(user_id):
                    db.remove_reseller(user_id)
                    revoked_count += 1
                    try:
                        await context.bot.send_message(
                            user_id,
                            format_text(
                                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                                f"     {heading('RESELLER ACCESS REVOKED')}\n"
                                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                                f"┌─────────────────────────┐\n"
                                f"│ ⚠️ {smallcaps('Your reseller access')}\n"
                                f"│    {smallcaps('has been revoked!')}\n"
                                f"│\n"
                                f"│ 🎟️ {smallcaps('Code')}: `{code}`\n"
                                f"│ 👑 {smallcaps('Reason')}: {smallcaps('Code deleted by admin')}\n"
                                f"└─────────────────────────┘\n\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                            )
                        )
                    except:
                        pass
            
            # Delete the code
            result = db.db.referral_codes.delete_one({"code": code})
            
            if result.deleted_count > 0:
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('REFERRAL CODE DELETED')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🎟️ {smallcaps('CODE')}: `{code}`\n"
                    f"│ 👥 {smallcaps('USERS REVOKED')}: {smallcaps(str(revoked_count))}\n"
                    f"└─────────────────────────┘\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                await update.message.reply_text(message)
            else:
                await update.message.reply_text("❌ Failed to delete referral code!")
                
        except Exception as e:
            logger.error(f"Deleterefcode error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def checkrefexpiry_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Check and revoke expired referral codes and their users"""
        try:
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n"
                    f"     {heading('CHECKING EXPIRED REFERRALS')}\n"
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n\n"
                    f"⏳ {smallcaps('Please wait...')}"
                )
            )
            
            from database import get_current_time, make_aware
            current_time = get_current_time()
            
            # Find expired referral codes
            expired_codes = db.db.referral_codes.find({
                "expires_at": {"$lt": current_time},
                "is_active": True
            })
            
            total_revoked = 0
            codes_processed = 0
            
            for referral in expired_codes:
                code = referral.get('code')
                users_redeemed = referral.get('users_redeemed', [])
                
                # Revoke reseller access for all users who redeemed this code
                for user_info in users_redeemed:
                    user_id = user_info.get('user_id')
                    if user_id and db.is_reseller(user_id):
                        db.remove_reseller(user_id)
                        total_revoked += 1
                        try:
                            await context.bot.send_message(
                                user_id,
                                format_text(
                                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                                    f"     {heading('RESELLER ACCESS EXPIRED')}\n"
                                    f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                                    f"┌─────────────────────────┐\n"
                                    f"│ ⚠️ {smallcaps('Your reseller access')}\n"
                                    f"│    {smallcaps('has expired!')}\n"
                                    f"│\n"
                                    f"│ 🎟️ {smallcaps('Code')}: `{code}`\n"
                                    f"│ 👑 {smallcaps('Reason')}: {smallcaps('Referral code expired')}\n"
                                    f"└─────────────────────────┘\n\n"
                                    f"💡 {smallcaps('Contact admin for new referral code.')}\n"
                                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                                )
                            )
                        except:
                            pass
                
                # Mark code as inactive
                db.db.referral_codes.update_one(
                    {"code": code},
                    {"$set": {"is_active": False, "expired_at": current_time}}
                )
                codes_processed += 1
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('EXPIRED REFERRALS PROCESSED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🎟️ {smallcaps('EXPIRED CODES')}: {smallcaps(str(codes_processed))}\n"
                f"│ 👥 {smallcaps('USERS REVOKED')}: {smallcaps(str(total_revoked))}\n"
                f"│ 🕐 {smallcaps('CHECKED AT')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await processing_msg.edit_text(message)
            
        except Exception as e:
            logger.error(f"Checkrefexpiry error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def refuserinfo_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Get info about user who redeemed referral code"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /refuserinfo <user_id>")
                return
            
            user_id = int(context.args[0])
            
            # Find which referral code this user redeemed
            referral = db.db.referral_codes.find_one({
                "users_redeemed.user_id": user_id
            })
            
            if not referral:
                await update.message.reply_text("❌ User not found in any referral code!")
                return
            
            # Get user info from referral
            user_info = None
            for u in referral.get('users_redeemed', []):
                if u.get('user_id') == user_id:
                    user_info = u
                    break
            
            if not user_info:
                await update.message.reply_text("❌ User info not found!")
                return
            
            from database import make_aware
            redeemed_at = user_info.get('redeemed_at')
            redeemed_at_str = make_aware(redeemed_at).strftime('%Y-%m-%d %H:%M:%S UTC') if redeemed_at else 'N/A'
            
            reseller_expiry = user_info.get('reseller_expiry')
            reseller_expiry_str = make_aware(reseller_expiry).strftime('%Y-%m-%d %H:%M:%S UTC') if reseller_expiry else 'N/A'
            
            # Check if still a reseller
            is_still_reseller = db.is_reseller(user_id)
            
            message = format_text(
                f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n"
                f"     {heading('REFERRAL USER INFO')}\n"
                f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🆔 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                f"│ 👤 {smallcaps('USERNAME')}: @{user_info.get('username', 'N/A')}\n"
                f"│ 🎟️ {smallcaps('CODE')}: `{referral.get('code')}`\n"
                f"│ 💰 {smallcaps('BALANCE GIVEN')}: {vip(f'₹{referral.get("balance")}')}\n"
                f"│ 📅 {smallcaps('REDEEMED AT')}: {smallcaps(redeemed_at_str)}\n"
                f"│ ⏰ {smallcaps('RESELLER EXPIRY')}: {smallcaps(reseller_expiry_str)}\n"
                f"│ ✅ {smallcaps('CURRENT STATUS')}: {smallcaps('RESELLER' if is_still_reseller else 'EXPIRED')}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID!")
        except Exception as e:
            logger.error(f"Refuserinfo error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Register handlers
    application.add_handler(CommandHandler("creferral", creferral_command))
    application.add_handler(CommandHandler("referral", referral_command))
    application.add_handler(CommandHandler("referrallist", referrallist_command))
    application.add_handler(CommandHandler("referralstats", referralstats_command))
    application.add_handler(CommandHandler("deleterefcode", deleterefcode_command))
    application.add_handler(CommandHandler("checkrefexpiry", checkrefexpiry_command))
    application.add_handler(CommandHandler("refuserinfo", refuserinfo_command))