import asyncio
import logging
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler

from utils.decorators import admin_required
from utils.validators import get_blocked_ports_list
from utils.fonts import heading, smallcaps, vip, format_text

logger = logging.getLogger(__name__)

def register_admin_handlers(application, db, config):
    """Register all admin commands"""
    
    @admin_required
    async def approve_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 2:
                await update.message.reply_text("❌ Usage: /approve <user_id> <days>")
                return
            
            user_id = int(context.args[0])
            days = int(context.args[1])
            
            if days <= 0 or days > 365:
                await update.message.reply_text("❌ Days must be between 1 and 365.")
                return
            
            from database import get_current_time, timedelta
            if db.approve_user(user_id, days, update.effective_user.id, is_trial=False):
                expires_at = get_current_time() + timedelta(days=days)
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('USER APPROVED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 👤 {smallcaps('USER')}: {smallcaps(str(user_id))}\n"
                        f"│ 📅 {smallcaps('DAYS')}: {smallcaps(str(days))}\n"
                        f"│ ⏰ {smallcaps('EXPIRES ON')}: {smallcaps(expires_at.strftime('%Y-%m-%d %H:%M:%S'))} UTC\n"
                        f"│ 🎮 {smallcaps('MAX ATTACKS')}: {smallcaps(str(config.MAX_CONCURRENT_ATTACKS_PER_USER))}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        format_text(
                            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                            f"     {heading('ACCOUNT APPROVED')}\n"
                            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                            f"{smallcaps(f'Congratulations! Your account has been approved for {days} days.')}\n"
                            f"{smallcaps(f'📅 Expires on: {expires_at.strftime("%Y-%m-%d %H:%M:%S")} UTC')}\n\n"
                            f"⚠️ {smallcaps(f'You can run up to {config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!')}\n\n"
                            f"{smallcaps('Use')} /help {smallcaps('to see available commands.')}\n\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                except Exception as e:
                    logger.error(f"Failed to notify user: {e}")
            else:
                await update.message.reply_text("❌ Failed to approve user.")
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID or days.")
        except Exception as e:
            logger.error(f"Approve error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def disapprove_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /disapprove <user_id>")
                return
            
            user_id = int(context.args[0])
            
            if db.disapprove_user(user_id):
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('USER DISAPPROVED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 👤 {smallcaps('USER')}: {smallcaps(str(user_id))}\n"
                        f"│ ❌ {smallcaps('STATUS')}: {smallcaps('REVOKED')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        "❌ Your access has been revoked. Please contact admin for more information."
                    )
                except Exception as e:
                    logger.error(f"Failed to notify user: {e}")
            else:
                await update.message.reply_text("❌ Failed to disapprove user.")
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID.")
        except Exception as e:
            logger.error(f"Disapprove error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def users_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            users = db.get_all_users()
            
            if not users:
                await update.message.reply_text("📭 No users found.")
                return
            
            approved_count = sum(1 for u in users if u.get("approved", False))
            total_attacks = sum(u.get("total_attacks", 0) for u in users)
            
            message = format_text(
                f"👥━━━━━━━━━━━━━━━━━━━━━━━👥\n"
                f"     {heading('USER STATISTICS')}\n"
                f"👥━━━━━━━━━━━━━━━━━━━━━━━👥\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📊 {smallcaps('TOTAL USERS')}: {smallcaps(str(len(users)))}\n"
                f"│ ✅ {smallcaps('APPROVED')}: {smallcaps(str(approved_count))}\n"
                f"│ 🎯 {smallcaps('TOTAL ATTACKS')}: {smallcaps(str(total_attacks))}\n"
                f"│ 🎮 {smallcaps('MAX CONCURRENT')}: {smallcaps(str(config.MAX_CONCURRENT_ATTACKS_PER_USER))}\n"
                f"└─────────────────────────┘\n\n"
                f"📋 {smallcaps('USER LIST')}:\n"
            )
            
            for idx, user in enumerate(users[:10], 1):
                user_id = user.get('user_id', 'Unknown')
                status = "✅" if user.get("approved", False) else "❌"
                attacks_count = user.get("total_attacks", 0)
                personal = "🔓" if user.get("can_use_personal", False) else "🔒"
                trial = "🎟️" if user.get("is_trial", False) else "💎"
                trial_attacks = f"🎯 Trial: {user.get('trial_attacks_used', 0)}/{config.TRIAL_ATTACKS_LIMIT}" if not user.get("approved", False) else ""
                message += f"{idx}. {user_id} {status} {personal} {trial} - {attacks_count} attacks {trial_attacks}\n"
            
            if len(users) > 10:
                message += f"\n*{smallcaps('And')} {len(users) - 10} {smallcaps('more users...')}*"
            
            message += format_text(
                f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Users command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def stats_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            from handlers.attack import get_total_active_attacks
            
            users = db.get_all_users()
            approved_users = [u for u in users if u.get("approved", False)]
            total_attacks = sum(u.get("total_attacks", 0) for u in users)
            
            resellers = db.get_resellers()
            allowed_groups = db.get_allowed_groups()
            key_stats = db.get_key_stats()
            personal_users = db.get_personal_users()
            hosted_bots = db.get_hosted_bots()
            
            total_active = get_total_active_attacks()
            
            active_users = set()
            from handlers.attack import active_attacks
            for attack_id, attack_info in active_attacks.items():
                active_users.add(attack_info.get('user_id'))
            
            trial_users = [u for u in users if not u.get("approved", False) and not u.get("trial_completed", False)]
            trial_completed_users = [u for u in users if not u.get("approved", False) and u.get("trial_completed", False)]
            
            message = format_text(
                f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n"
                f"     {heading('BOT STATISTICS')}\n"
                f"📊━━━━━━━━━━━━━━━━━━━━━━━📊\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👥 {smallcaps('USERS')}:\n"
                f"│   ├─ {smallcaps('TOTAL')}: {smallcaps(str(len(users)))}\n"
                f"│   ├─ {smallcaps('APPROVED')}: {smallcaps(str(len(approved_users)))}\n"
                f"│   ├─ {smallcaps('PERSONAL')}: {smallcaps(str(len(personal_users)))}\n"
                f"│   ├─ {smallcaps('TRIAL ACTIVE')}: {smallcaps(str(len(trial_users)))}\n"
                f"│   └─ {smallcaps('TRIAL COMPLETED')}: {smallcaps(str(len(trial_completed_users)))}\n"
                f"│\n"
                f"│ 🎯 {smallcaps('ATTACKS')}:\n"
                f"│   ├─ {smallcaps('TOTAL')}: {smallcaps(str(total_attacks))}\n"
                f"│   ├─ {smallcaps('CURRENTLY ACTIVE')}: {smallcaps(str(total_active))}\n"
                f"│   └─ {smallcaps('ACTIVE USERS')}: {smallcaps(str(len(active_users)))}\n"
                f"│\n"
                f"│ 🔑 {smallcaps('KEYS')}:\n"
                f"│   ├─ {smallcaps('TOTAL')}: {smallcaps(str(key_stats['total']))}\n"
                f"│   ├─ {smallcaps('REDEEMED')}: {smallcaps(str(key_stats['redeemed']))}\n"
                f"│   ├─ {smallcaps('UNUSED')}: {smallcaps(str(key_stats['unused']))}\n"
                f"│   ├─ {smallcaps('EXPIRED')}: {smallcaps(str(key_stats['expired']))}\n"
                f"│   └─ {smallcaps('TRIAL')}: {smallcaps(str(key_stats['trial']))}\n"
                f"│\n"
                f"│ 👑 {smallcaps('RESELLERS')}: {smallcaps(str(len(resellers)))}\n"
                f"│ 📢 {smallcaps('ALLOWED GROUPS')}: {smallcaps(str(len(allowed_groups)))}\n"
                f"│ 🤖 {smallcaps('HOSTED BOTS')}: {smallcaps(str(len(hosted_bots)))}\n"
                f"│ 🎮 {smallcaps('MAX PER USER')}: {smallcaps(str(config.MAX_CONCURRENT_ATTACKS_PER_USER))}\n"
                f"│ 🌍 {smallcaps('MAX GLOBAL')}: {smallcaps(str(config.MAX_TOTAL_CONCURRENT_ATTACKS))}\n"
                f"│ ⏱️ {smallcaps('MAX DURATION')}: {smallcaps(str(config.MAX_ATTACK_DURATION))}s\n"
                f"│ ⏱️ {smallcaps('MIN DURATION')}: {smallcaps(str(config.MIN_ATTACK_DURATION))}s\n"
                f"│ 🎟️ {smallcaps('TRIAL HOURS')}: {smallcaps(str(config.TRIAL_DURATION_HOURS))}\n"
                f"│ 🎯 {smallcaps('TRIAL ATTACKS')}: {smallcaps(str(config.TRIAL_ATTACKS_LIMIT))}\n"
                f"└─────────────────────────┘\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Stats command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def blocked_ports_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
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
            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
        )
        await update.message.reply_text(message)
    
    @admin_required
    async def add_reseller_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                        f"     {heading('ADD RESELLER')}\n"
                        f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                        f"❌ {smallcaps('Usage')}: /addreseller <user_id> [balance] [expiry_days]\n\n"
                        f"{smallcaps('Example')}: /addreseller 123456789 1000 30\n\n"
                        f"📝 {smallcaps('Parameters')}:\n"
                        f"├─• {smallcaps('user_id')} - {smallcaps('Telegram user ID')}\n"
                        f"├─• {smallcaps('balance')} - {smallcaps('Initial balance (default: 0)')}\n"
                        f"└─• {smallcaps('expiry_days')} - {smallcaps('Account expiry in days (default: 30)')}\n\n"
                        f"⚠️ {smallcaps('Only admins can use this!')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            balance = float(context.args[1]) if len(context.args) > 1 else 0
            expiry_days = int(context.args[2]) if len(context.args) > 2 else 30
            username = context.args[3] if len(context.args) > 3 else None
            
            if db.add_reseller(user_id, username, update.effective_user.id):
                if balance > 0:
                    db.add_reseller_balance(user_id, balance)
                
                db.set_reseller_expiry(user_id, expiry_days)
                
                from database import get_current_time, timedelta
                expires_at = get_current_time() + timedelta(days=expiry_days)
                
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('RESELLER ADDED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                        f"│ 💵 {smallcaps('BALANCE')}: {vip(f'₹{balance}')}\n"
                        f"│ 📅 {smallcaps('EXPIRES')}: {smallcaps(expires_at.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                        f"│ 👑 {smallcaps('ROLE')}: {smallcaps('RESELLER')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        format_text(
                            f"🎉━━━━━━━━━━━━━━━━━━━━━━━🎉\n"
                            f"     {heading('WELCOME TO RESELLER PROGRAM')}\n"
                            f"🎉━━━━━━━━━━━━━━━━━━━━━━━🎉\n\n"
                            f"┌─────────────────────────┐\n"
                            f"│ {smallcaps('Congratulations! You are')}\n"
                            f"│ {smallcaps('now a Reseller!')}\n"
                            f"│\n"
                            f"│ 💵 {smallcaps('Initial Balance')}: {vip(f'₹{balance}')}\n"
                            f"│ 📅 {smallcaps('Expires')}: {smallcaps(expires_at.strftime('%Y-%m-%d'))}\n"
                            f"└─────────────────────────┘\n\n"
                            f"{smallcaps('Your permissions')}:\n"
                            f"🔹 /genkey <days> - {smallcaps('Generate keys (deducts balance)')}\n"
                            f"🔹 /mybalance - {smallcaps('Check your balance')}\n"
                            f"🔹 /trial <count> - {smallcaps('Generate trial keys (free)')}\n"
                            f"🔹 /keys - {smallcaps('View your generated keys')}\n\n"
                            f"⚠️ {smallcaps(f'Each key costs ₹{db.get_key_price(1)}-₹{db.get_key_price(365)} based on days')}\n\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                except Exception as e:
                    logger.error(f"Failed to notify reseller: {e}")
            else:
                await update.message.reply_text("❌ Failed to add reseller.")
                
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID or amount.")
        except Exception as e:
            logger.error(f"Add reseller error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def remove_reseller_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /removereseller <user_id>")
                return
            
            user_id = int(context.args[0])
            
            if db.remove_reseller(user_id):
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('RESELLER REMOVED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                        f"│ 👑 {smallcaps('ROLE')}: {smallcaps('REVOKED')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        format_text(
                            f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                            f"     {heading('RESELLER STATUS REVOKED')}\n"
                            f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                            f"{smallcaps('Your reseller status has been revoked.')}\n"
                            f"{smallcaps('Please contact admin for more information.')}\n\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                except Exception as e:
                    logger.error(f"Failed to notify user: {e}")
            else:
                await update.message.reply_text("❌ Failed to remove reseller.")
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID.")
        except Exception as e:
            logger.error(f"Remove reseller error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def resellers_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            resellers = db.get_resellers()
            
            if not resellers:
                await update.message.reply_text(
                    format_text(
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                        f"     {heading('NO RESELLERS')}\n"
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                        f"{smallcaps('No resellers found.')}\n\n"
                        f"{smallcaps('Use')} /addreseller {smallcaps('to add one.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            message = format_text(
                f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n"
                f"     {heading('RESELLERS LIST')}\n"
                f"👑━━━━━━━━━━━━━━━━━━━━━━━👑\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📊 {smallcaps('TOTAL')}: {smallcaps(str(len(resellers)))}\n"
                f"└─────────────────────────┘\n\n"
            )
            
            for idx, reseller in enumerate(resellers, 1):
                balance = db.get_reseller_balance(reseller['user_id'])
                message += (
                    f"{idx}. 🆔 {reseller['user_id']}\n"
                    f"   ├─👤 @{reseller.get('username', 'N/A')}\n"
                    f"   ├─💰 {smallcaps('Balance')}: {vip(f'₹{balance}')}\n"
                    f"   ├─✅ {smallcaps('Approved')}: {reseller.get('total_approved', 0)}\n"
                    f"   └─🔑 {smallcaps('Keys')}: {reseller.get('total_keys_generated', 0)}\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Resellers command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Add Balance to Reseller
    @admin_required
    async def addbalance_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Add balance to reseller"""
        try:
            if len(context.args) < 2:
                await update.message.reply_text(
                    format_text(
                        f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n"
                        f"     {heading('ADD RESELLER BALANCE')}\n"
                        f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n\n"
                        f"❌ {smallcaps('Usage')}: /addbalance <user_id> <amount>\n\n"
                        f"{smallcaps('Example')}: /addbalance 123456789 1000\n\n"
                        f"📝 {smallcaps('This will add balance to reseller account')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            amount = float(context.args[1])
            
            if amount <= 0:
                await update.message.reply_text("❌ Amount must be greater than 0")
                return
            
            if not db.is_reseller(user_id):
                await update.message.reply_text("❌ This user is not a reseller! Use /addreseller first.")
                return
            
            if db.add_reseller_balance(user_id, amount):
                new_balance = db.get_reseller_balance(user_id)
                db.log_reseller_transaction(user_id, "add_balance", amount, f"Admin added ₹{amount}")
                
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('BALANCE ADDED')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 👤 {smallcaps('RESELLER ID')}: {smallcaps(str(user_id))}\n"
                    f"│ 💰 {smallcaps('AMOUNT ADDED')}: {vip(f'₹{amount}')}\n"
                    f"│ 💵 {smallcaps('NEW BALANCE')}: {vip(f'₹{new_balance}')}\n"
                    f"└─────────────────────────┘\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        format_text(
                            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                            f"     {heading('BALANCE ADDED')}\n"
                            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                            f"┌─────────────────────────┐\n"
                            f"│ 💰 {smallcaps('Amount')}: {vip(f'₹{amount}')}\n"
                            f"│ 💵 {smallcaps('New Balance')}: {vip(f'₹{new_balance}')}\n"
                            f"└─────────────────────────┘\n\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                except:
                    pass
                
                await update.message.reply_text(message)
            else:
                await update.message.reply_text("❌ Failed to add balance")
                
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID or amount")
        except Exception as e:
            logger.error(f"Addbalance error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Check Reseller Balance
    @admin_required
    async def resellerbalance_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Check reseller balance"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /resellerbalance <user_id>")
                return
            
            user_id = int(context.args[0])
            
            if not db.is_reseller(user_id):
                await update.message.reply_text("❌ This user is not a reseller")
                return
            
            balance = db.get_reseller_balance(user_id)
            stats = db.get_reseller_stats(user_id)
            expires_at = stats.get("expires_at")
            
            from database import make_aware, get_current_time
            expiry_text = "Never"
            if expires_at:
                expires_at = make_aware(expires_at)
                days_left = (expires_at - get_current_time()).days
                expiry_text = f"{days_left} days left" if days_left > 0 else "EXPIRED"
            
            message = format_text(
                f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n"
                f"     {heading('RESELLER DETAILS')}\n"
                f"💰━━━━━━━━━━━━━━━━━━━━━━━💰\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                f"│ 💵 {smallcaps('BALANCE')}: {vip(f'₹{balance}')}\n"
                f"│ 🔑 {smallcaps('TOTAL KEYS')}: {smallcaps(str(stats.get('total_keys', 0)))}\n"
                f"│ ✅ {smallcaps('REDEEMED KEYS')}: {smallcaps(str(stats.get('redeemed_keys', 0)))}\n"
                f"│ 💰 {smallcaps('TOTAL EARNED')}: {vip(f'₹{stats.get("total_earned", 0)}')}\n"
                f"│ ⏰ {smallcaps('EXPIRY')}: {smallcaps(expiry_text)}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID")
        except Exception as e:
            logger.error(f"Resellerbalance error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Set Reseller Expiry
    @admin_required
    async def setresellerexpiry_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Set reseller expiry date"""
        try:
            if len(context.args) < 2:
                await update.message.reply_text(
                    "❌ Usage: /setresellerexpiry <user_id> <days>\n\n"
                    "Example: /setresellerexpiry 123456789 30\n\n"
                    "This will set reseller expiry to 30 days from now"
                )
                return
            
            user_id = int(context.args[0])
            days = int(context.args[1])
            
            if days <= 0:
                await update.message.reply_text("❌ Days must be greater than 0")
                return
            
            if not db.is_reseller(user_id):
                await update.message.reply_text("❌ This user is not a reseller")
                return
            
            if db.set_reseller_expiry(user_id, days):
                from database import get_current_time, timedelta
                expires_at = get_current_time() + timedelta(days=days)
                
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('RESELLER EXPIRY SET')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 👤 {smallcaps('RESELLER ID')}: {smallcaps(str(user_id))}\n"
                    f"│ 📅 {smallcaps('EXPIRES')}: {smallcaps(expires_at.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                    f"│ ⏰ {smallcaps('DAYS')}: {smallcaps(str(days))}\n"
                    f"└─────────────────────────┘\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                
                await update.message.reply_text(message)
            else:
                await update.message.reply_text("❌ Failed to set expiry")
                
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID or days")
        except Exception as e:
            logger.error(f"Setresellerexpiry error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def add_personal_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n"
                        f"     {heading('ADD PERSONAL USER')}\n"
                        f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n\n"
                        f"❌ {smallcaps('Usage')}: /addpersonal <user_id>\n\n"
                        f"{smallcaps('Example')}: /addpersonal 123456789\n\n"
                        f"📝 {smallcaps('This allows user to use bot in')}:\n"
                        f"├─• {smallcaps('Private chats')}\n"
                        f"├─• {smallcaps('Personal messages')}\n"
                        f"└─• {smallcaps('Anywhere they want')}\n\n"
                        f"⚠️ {smallcaps('Use carefully!')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            
            if db.add_personal_user(user_id):
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('PERSONAL USER ADDED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                        f"│ ✅ {smallcaps('STATUS')}: {smallcaps('PERSONAL USE ALLOWED')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"📝 {smallcaps('This user can now use the bot')}\n"
                        f"   {smallcaps('in private chats!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        format_text(
                            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                            f"     {heading('PERSONAL ACCESS GRANTED')}\n"
                            f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                            f"┌─────────────────────────┐\n"
                            f"│ 🎉 {smallcaps('Congratulations!')}\n"
                            f"│ {smallcaps('You can now use this bot')}\n"
                            f"│ {smallcaps('in private chats!')}\n"
                            f"└─────────────────────────┘\n\n"
                            f"⚠️ {smallcaps(f'Remember: You can run {config.MAX_CONCURRENT_ATTACKS_PER_USER} attacks at once!')}\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                except Exception as e:
                    logger.error(f"Failed to notify user: {e}")
            else:
                await update.message.reply_text("❌ Failed to add personal user. User might not exist.")
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID.")
        except Exception as e:
            logger.error(f"Add personal user error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def remove_personal_user_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    "❌ Usage: /removepersonal <user_id>\n\n"
                    "Example: /removepersonal 123456789"
                )
                return
            
            user_id = int(context.args[0])
            
            if db.remove_personal_user(user_id):
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('PERSONAL USER REMOVED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                        f"│ ❌ {smallcaps('STATUS')}: {smallcaps('PERSONAL USE REVOKED')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"📝 {smallcaps('This user can now ONLY use')}\n"
                        f"   {smallcaps('the bot in authorized groups.')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        format_text(
                            f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                            f"     {heading('PERSONAL ACCESS REVOKED')}\n"
                            f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                            f"┌─────────────────────────┐\n"
                            f"│ ⚠️ {smallcaps('Your personal use')}\n"
                            f"│    {smallcaps('permission has been')}\n"
                            f"│    {smallcaps('revoked!')}\n"
                            f"└─────────────────────────┘\n\n"
                            f"📝 {smallcaps('You can now ONLY use')}\n"
                            f"   {smallcaps('the bot in authorized')}\n"
                            f"   {smallcaps('groups.')}\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                except Exception as e:
                    logger.error(f"Failed to notify user: {e}")
            else:
                await update.message.reply_text("❌ Failed to remove personal user.")
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID.")
        except Exception as e:
            logger.error(f"Remove personal user error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def personal_users_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            personal_users = db.get_personal_users()
            
            if not personal_users:
                await update.message.reply_text(
                    format_text(
                        f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n"
                        f"     {heading('PERSONAL USERS LIST')}\n"
                        f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n\n"
                        f"❌ {smallcaps('No personal users found.')}\n\n"
                        f"💡 {smallcaps('Use')} /addpersonal {smallcaps('to add users.')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            message = format_text(
                f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n"
                f"     {heading('PERSONAL USERS LIST')}\n"
                f"👤━━━━━━━━━━━━━━━━━━━━━━━👤\n\n"
                f"📊 {smallcaps('Total')}: {smallcaps(str(len(personal_users)))}\n\n"
            )
            
            for idx, user in enumerate(personal_users, 1):
                user_id = user.get('user_id', 'Unknown')
                username = user.get('username', 'N/A')
                approved = "✅" if user.get('approved', False) else "❌"
                
                message += (
                    f"{idx}. 🆔 {user_id}\n"
                    f"   ├─👤 @{username}\n"
                    f"   ├─📊 {smallcaps('Status')}: {smallcaps(approved)}\n"
                    f"   └─🎯 {smallcaps('Attacks')}: {user.get('total_attacks', 0)}\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Personal users command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def add_group_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                        f"     {heading('ADD ALLOWED GROUP')}\n"
                        f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                        f"❌ {smallcaps('Usage')}: /addgroup <group_id> [group_name]\n\n"
                        f"{smallcaps('Example')}: /addgroup -100123456789 My Group\n\n"
                        f"⚠️ {smallcaps('Only admins can use this!')}"
                    )
                )
                return
            
            group_id = int(context.args[0])
            group_name = ' '.join(context.args[1:]) if len(context.args) > 1 else None
            
            if db.add_allowed_group(group_id, group_name, update.effective_user.id):
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('GROUP ADDED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🆔 {smallcaps('GROUP ID')}: {smallcaps(str(group_id))}\n"
                        f"│ 📛 {smallcaps('NAME')}: {smallcaps(group_name or 'N/A')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            else:
                await update.message.reply_text("❌ Failed to add group.")
        except ValueError:
            await update.message.reply_text("❌ Invalid group ID.")
        except Exception as e:
            logger.error(f"Add group error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def remove_group_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /removegroup <group_id>")
                return
            
            group_id = int(context.args[0])
            
            if db.remove_allowed_group(group_id):
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('GROUP REMOVED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🆔 {smallcaps('GROUP ID')}: {smallcaps(str(group_id))}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            else:
                await update.message.reply_text("❌ Failed to remove group.")
        except ValueError:
            await update.message.reply_text("❌ Invalid group ID.")
        except Exception as e:
            logger.error(f"Remove group error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def groups_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            groups = db.get_allowed_groups()
            
            if not groups:
                await update.message.reply_text(
                    format_text(
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                        f"     {heading('ALLOWED GROUPS')}\n"
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                        f"❌ {smallcaps('No groups in allowed list.')}\n\n"
                        f"💡 {smallcaps('Use')} /addgroup {smallcaps('to add groups!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            message = format_text(
                f"📋━━━━━━━━━━━━━━━━━━━━━━━📋\n"
                f"     {heading('ALLOWED GROUPS')}\n"
                f"📋━━━━━━━━━━━━━━━━━━━━━━━📋\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📊 {smallcaps('TOTAL')}: {smallcaps(str(len(groups)))}\n"
                f"└─────────────────────────┘\n\n"
            )
            
            for idx, group in enumerate(groups, 1):
                message += (
                    f"{idx}. 🆔 {smallcaps('GROUP ID')}: {group['group_id']}\n"
                    f"   ├─📛 {smallcaps('NAME')}: {group.get('group_name', 'N/A')}\n"
                    f"   └─🕐 {smallcaps('ADDED')}: {group.get('added_at').strftime('%Y-%m-%d') if group.get('added_at') else 'N/A'}\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Groups command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def delkey_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"🗑️━━━━━━━━━━━━━━━━━━━━━━━🗑️\n"
                        f"     {heading('DELETE KEY')}\n"
                        f"🗑️━━━━━━━━━━━━━━━━━━━━━━━🗑️\n\n"
                        f"❌ {smallcaps('Usage')}: /delkey <key>\n\n"
                        f"{smallcaps('Example')}: /delkey ABC123XYZ\n\n"
                        f"⚠️ {smallcaps('Note: This will also revoke access for any user who used this key!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            key = context.args[0].upper()
            
            key_data = db.keys.find_one({"key": key})
            if not key_data:
                await update.message.reply_text("❌ Key not found.")
                return
            
            was_redeemed = key_data.get('is_redeemed', False)
            redeemed_user = key_data.get('redeemed_by', None)
            is_trial = key_data.get('is_trial', False)
            
            if db.delete_key(key):
                message = format_text(
                    f"🗑️━━━━━━━━━━━━━━━━━━━━━━━🗑️\n"
                    f"     ✅ {heading('KEY DELETED')} ✅\n"
                    f"🗑️━━━━━━━━━━━━━━━━━━━━━━━🗑️\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🔑 {smallcaps('KEY')}: `{key}`\n"
                    f"│ 📊 {smallcaps('TYPE')}: {'🎟️ TRIAL' if is_trial else '🔑 PAID'}\n"
                    f"│ 👤 {smallcaps('CREATED BY')}: {key_data.get('created_by_name', key_data.get('created_by'))}\n"
                    f"│ 📅 {smallcaps('CREATED')}: {key_data.get('created_at').strftime('%Y-%m-%d %H:%M') if key_data.get('created_at') else 'N/A'}\n"
                    f"│ ⏰ {smallcaps('EXPIRY')}: {key_data.get('expires_at').strftime('%Y-%m-%d %H:%M') if key_data.get('expires_at') else 'N/A'}\n"
                    f"│ ✅ {smallcaps('REDEEMED')}: {'Yes' if was_redeemed else 'No'}\n"
                )
                
                if was_redeemed and redeemed_user:
                    message += f"│ 👤 {smallcaps('USER ACCESS')}: ❌ {smallcaps('REVOKED')}\n"
                    message += f"│ 🆔 {smallcaps('USER ID')}: {redeemed_user}\n"
                else:
                    message += f"│ 📊 {smallcaps('STATUS')}: {smallcaps('Deleted (Unused)')}\n"
                
                message += format_text(
                    f"└─────────────────────────┘\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            else:
                message = "❌ Failed to delete key."
            
            await update.message.reply_text(message)
        except Exception as e:
            logger.error(f"Delkey error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Trial Reset Commands
    @admin_required
    async def resettrial_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Reset trial attacks for a specific user"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                        f"     {heading('RESET USER TRIAL')}\n"
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                        f"❌ {smallcaps('Usage')}: /resettrial <user_id>\n\n"
                        f"{smallcaps('Example')}: /resettrial 123456789\n\n"
                        f"📝 {smallcaps('This will')}:\n"
                        f"├─• {smallcaps('Reset trial attacks count to 0')}\n"
                        f"├─• {smallcaps('Mark trial as NOT completed')}\n"
                        f"└─• {smallcaps('User can use trial attacks again')}\n\n"
                        f"⚠️ {smallcaps('Admin only command!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            
            user = db.get_user(user_id)
            if not user:
                await update.message.reply_text("❌ User not found!")
                return
            
            trial_used = user.get("trial_attacks_used", 0)
            trial_completed = user.get("trial_completed", False)
            
            if db.reset_user_trial(user_id):
                from database import get_current_time
                current_time = get_current_time()
                
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('USER TRIAL RESET SUCCESSFULLY')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 👤 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                    f"│ 👤 {smallcaps('USERNAME')}: @{user.get('username', 'N/A')}\n"
                    f"│ 📊 {smallcaps('PREVIOUS USED')}: {trial_used}/{config.TRIAL_ATTACKS_LIMIT}\n"
                    f"│ ✅ {smallcaps('STATUS')}: {'COMPLETED' if trial_completed else 'ACTIVE'} → {smallcaps('RESET')}\n"
                    f"│ 🕐 {smallcaps('RESET TIME')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                    f"└─────────────────────────┘\n\n"
                    f"📝 {smallcaps(f'User can now use {config.TRIAL_ATTACKS_LIMIT} free attacks again!')}\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
                
                try:
                    await context.bot.send_message(
                        user_id,
                        format_text(
                            f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                            f"     {heading('TRIAL RESET BY ADMIN')}\n"
                            f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                            f"┌─────────────────────────┐\n"
                            f"│ 🔄 {smallcaps('Admin has reset your')}\n"
                            f"│    {smallcaps('trial attacks!')}\n"
                            f"│\n"
                            f"│ 🎯 {smallcaps(f'You now have {config.TRIAL_ATTACKS_LIMIT} FREE attacks')}\n"
                            f"│    {smallcaps('available again!')}\n"
                            f"└─────────────────────────┘\n\n"
                            f"💡 {smallcaps('Use')} /attack {smallcaps('to start your free attacks!')}\n\n"
                            f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                            f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                        )
                    )
                except Exception as e:
                    logger.error(f"Failed to notify user {user_id}: {e}")
                
                await update.message.reply_text(message)
            else:
                await update.message.reply_text("❌ Failed to reset trial. Please try again.")
                
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID. Please enter a valid number.")
        except Exception as e:
            logger.error(f"Resettrial command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def resetalltrial_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Reset trial attacks for ALL users"""
        try:
            confirm_msg = await update.message.reply_text(
                format_text(
                    f"⚠️━━━━━━━━━━━━━━━━━━━━━━━⚠️\n"
                    f"     {heading('CONFIRM RESET ALL TRIALS')}\n"
                    f"⚠️━━━━━━━━━━━━━━━━━━━━━━━⚠️\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ ⚠️ {smallcaps('This will reset trial')}\n"
                    f"│    {smallcaps('attacks for EVERY user!')}\n"
                    f"│\n"
                    f"│ 📊 {smallcaps('This action CANNOT be')}\n"
                    f"│    {smallcaps('undone!')}\n"
                    f"└─────────────────────────┘\n\n"
                    f"✅ {smallcaps('To confirm, type')}:\n"
                    f"   /confirm_resetalltrial\n\n"
                    f"❌ {smallcaps('To cancel, type')}:\n"
                    f"   /cancel_resetalltrial\n\n"
                    f"⏳ {smallcaps('You have 30 seconds to decide...')}\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            )
            
            context.user_data['confirm_reset_trial'] = True
            context.user_data['confirm_msg_id'] = confirm_msg.message_id
            
            async def clear_confirmation():
                await asyncio.sleep(30)
                if 'confirm_reset_trial' in context.user_data:
                    del context.user_data['confirm_reset_trial']
                    await update.message.reply_text("⏰ Trial reset cancelled (timeout).")
            
            asyncio.create_task(clear_confirmation())
            
        except Exception as e:
            logger.error(f"Resetalltrial command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def confirm_resetalltrial_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Confirm and execute reset all trials"""
        try:
            if not context.user_data.get('confirm_reset_trial'):
                await update.message.reply_text("❌ No pending reset confirmation. Use /resetalltrial first.")
                return
            
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n"
                    f"     {heading('RESETTING ALL TRIALS')}\n"
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n\n"
                    f"⏳ {smallcaps('Fetching users and resetting trial attacks...')}"
                )
            )
            
            trial_users = db.get_trial_users()
            total_users = len(trial_users)
            result = db.reset_all_users_trial()
            
            from database import get_current_time
            current_time = get_current_time()
            
            notified_count = 0
            for idx, user in enumerate(trial_users[:10], 1):
                user_id = user.get('user_id')
                if user_id:
                    try:
                        await context.bot.send_message(
                            user_id,
                            format_text(
                                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                                f"     {heading('TRIAL RESET BY ADMIN')}\n"
                                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                                f"┌─────────────────────────┐\n"
                                f"│ 🔄 {smallcaps('Admin has reset trial')}\n"
                                f"│    {smallcaps('attacks for ALL users!')}\n"
                                f"│\n"
                                f"│ 🎯 {smallcaps(f'You now have {config.TRIAL_ATTACKS_LIMIT} FREE attacks')}\n"
                                f"│    {smallcaps('available again!')}\n"
                                f"└─────────────────────────┘\n\n"
                                f"💡 {smallcaps('Use')} /attack {smallcaps('to start your free attacks!')}\n\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                            )
                        )
                        notified_count += 1
                    except:
                        pass
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('ALL TRIALS RESET SUCCESSFULLY')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👥 {smallcaps('TOTAL USERS AFFECTED')}: {result['modified']}\n"
                f"│ 👥 {smallcaps('USERS WITH TRIAL DATA')}: {total_users}\n"
                f"│ 📢 {smallcaps('NOTIFIED USERS')}: {notified_count}\n"
                f"│ 🕐 {smallcaps('RESET TIME')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"📝 {smallcaps('WHAT WAS RESET')}:\n"
                f"├─• {smallcaps('All users trial attack count → 0')}\n"
                f"├─• {smallcaps('All users trial status → NOT COMPLETED')}\n"
                f"└─• {smallcaps(f'All users can use {config.TRIAL_ATTACKS_LIMIT} free attacks again')}\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await processing_msg.edit_text(message)
            del context.user_data['confirm_reset_trial']
            
        except Exception as e:
            logger.error(f"Confirm resetalltrial error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def cancel_resetalltrial_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Cancel reset all trials"""
        try:
            if 'confirm_reset_trial' in context.user_data:
                del context.user_data['confirm_reset_trial']
                await update.message.reply_text(
                    format_text(
                        f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                        f"     {heading('RESET CANCELLED')}\n"
                        f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                        f"{smallcaps('Trial reset has been cancelled.')}\n"
                        f"{smallcaps('No changes were made.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            else:
                await update.message.reply_text("❌ No pending reset to cancel.")
        except Exception as e:
            logger.error(f"Cancel resetalltrial error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def trialusers_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """List all users who have used trial attacks"""
        try:
            trial_users = db.get_trial_users()
            
            if not trial_users:
                await update.message.reply_text(
                    format_text(
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                        f"     {heading('TRIAL USERS LIST')}\n"
                        f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                        f"❌ {smallcaps('No users have used trial attacks yet.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            total_users = len(trial_users)
            total_trial_attacks = sum(u.get('trial_attacks_used', 0) for u in trial_users)
            completed_count = sum(1 for u in trial_users if u.get('trial_completed', False))
            
            message = format_text(
                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n"
                f"     {heading('TRIAL USERS LIST')}\n"
                f"🎟️━━━━━━━━━━━━━━━━━━━━━━━🎟️\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 👥 {smallcaps('TOTAL USERS')}: {smallcaps(str(total_users))}\n"
                f"│ 🎯 {smallcaps('TOTAL TRIAL ATTACKS')}: {smallcaps(str(total_trial_attacks))}\n"
                f"│ ✅ {smallcaps('TRIAL COMPLETED')}: {smallcaps(str(completed_count))}\n"
                f"│ ⏳ {smallcaps('TRIAL ACTIVE')}: {smallcaps(str(total_users - completed_count))}\n"
                f"└─────────────────────────┘\n\n"
                f"📋 {smallcaps('USER LIST')}:\n"
            )
            
            for idx, user in enumerate(trial_users[:20], 1):
                user_id = user.get('user_id', 'Unknown')
                username = user.get('username', 'N/A')
                trial_used = user.get('trial_attacks_used', 0)
                trial_completed = user.get('trial_completed', False)
                status = "✅ COMPLETED" if trial_completed else f"🎟️ ACTIVE ({trial_used}/{config.TRIAL_ATTACKS_LIMIT})"
                
                message += (
                    f"{idx}. 🆔 {user_id}\n"
                    f"   ├─👤 @{username}\n"
                    f"   └─📊 {smallcaps(status)}\n\n"
                )
            
            if len(trial_users) > 20:
                message += f"\n*{smallcaps('And')} {len(trial_users) - 20} {smallcaps('more users...')}*"
            
            message += format_text(
                f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 {smallcaps('Commands')}:\n"
                f"├─ /resettrial <user_id> - {smallcaps('Reset single user')}\n"
                f"└─ /resetalltrial - {smallcaps('Reset ALL users')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Trialusers command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Global Personal Access Commands
    @admin_required
    async def allpersonal_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Enable global personal access - ALL users (including new) get personal use"""
        try:
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n"
                    f"     {heading('ENABLING GLOBAL PERSONAL ACCESS')}\n"
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n\n"
                    f"⏳ {smallcaps('Processing...')}\n"
                    f"🟢 {smallcaps('This will allow ALL users (current and future) to use bot in private chats.')}"
                )
            )
            
            db.set_global_personal_access(True)
            result = db.update_all_users_personal_access(True)
            
            from database import get_current_time
            current_time = get_current_time()
            
            all_users = db.get_all_users()
            for idx, user in enumerate(all_users[:10], 1):
                user_id = user.get('user_id')
                if user_id:
                    try:
                        await context.bot.send_message(
                            user_id,
                            format_text(
                                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                                f"     {heading('PERSONAL ACCESS GRANTED')}\n"
                                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                                f"┌─────────────────────────┐\n"
                                f"│ 🎉 {smallcaps('Admin has enabled')}\n"
                                f"│    {smallcaps('GLOBAL personal access!')}\n"
                                f"│\n"
                                f"│ {smallcaps('You can now use this bot')}\n"
                                f"│ {smallcaps('in private chats!')}\n"
                                f"└─────────────────────────┘\n\n"
                                f"📝 {smallcaps('Any NEW user will also get')}\n"
                                f"   {smallcaps('personal access automatically!')}\n\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                            )
                        )
                    except:
                        pass
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('GLOBAL PERSONAL ACCESS ENABLED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🌍 {smallcaps('GLOBAL SETTING')}: 🟢 {smallcaps('ENABLED')}\n"
                f"│ 👥 {smallcaps('EXISTING USERS UPDATED')}: {result['modified']}\n"
                f"│ 📝 {smallcaps('NEW USERS')}: {smallcaps('WILL GET AUTO ACCESS')}\n"
                f"│ 🕐 {smallcaps('COMPLETED')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"📝 {smallcaps('WHAT HAPPENS NOW')}:\n"
                f"├─• ✅ {smallcaps('ALL existing users can use bot in private chats')}\n"
                f"├─• ✅ {smallcaps('ANY new user will automatically get personal access')}\n"
                f"└─• 🔴 {smallcaps('Use')} /removeallpersonal {smallcaps('to disable this')}\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await processing_msg.edit_text(message)
            
        except Exception as e:
            logger.error(f"Allpersonal command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def removeallpersonal_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Disable global personal access - Remove personal access from ALL users"""
        try:
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n"
                    f"     {heading('DISABLING GLOBAL PERSONAL ACCESS')}\n"
                    f"🔄━━━━━━━━━━━━━━━━━━━━━━━🔄\n\n"
                    f"⏳ {smallcaps('Processing...')}\n"
                    f"🔴 {smallcaps('This will remove personal access from ALL users.')}"
                )
            )
            
            db.set_global_personal_access(False)
            result = db.update_all_users_personal_access(False)
            
            from database import get_current_time
            current_time = get_current_time()
            
            all_users = db.get_all_users()
            for idx, user in enumerate(all_users[:10], 1):
                user_id = user.get('user_id')
                if user_id:
                    try:
                        await context.bot.send_message(
                            user_id,
                            format_text(
                                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n"
                                f"     {heading('PERSONAL ACCESS REVOKED')}\n"
                                f"❌━━━━━━━━━━━━━━━━━━━━━━━❌\n\n"
                                f"┌─────────────────────────┐\n"
                                f"│ ⚠️ {smallcaps('Admin has disabled')}\n"
                                f"│    {smallcaps('GLOBAL personal access!')}\n"
                                f"│\n"
                                f"│ {smallcaps('You can now ONLY use this')}\n"
                                f"│ {smallcaps('bot in authorized groups.')}\n"
                                f"└─────────────────────────┘\n\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                            )
                        )
                    except:
                        pass
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('GLOBAL PERSONAL ACCESS DISABLED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🌍 {smallcaps('GLOBAL SETTING')}: 🔴 {smallcaps('DISABLED')}\n"
                f"│ 👥 {smallcaps('EXISTING USERS UPDATED')}: {result['modified']}\n"
                f"│ 📝 {smallcaps('NEW USERS')}: {smallcaps('WILL NOT GET AUTO ACCESS')}\n"
                f"│ 🕐 {smallcaps('COMPLETED')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"📝 {smallcaps('WHAT HAPPENS NOW')}:\n"
                f"├─• ❌ {smallcaps('All users can ONLY use bot in authorized groups')}\n"
                f"├─• ❌ {smallcaps('New users will NOT get personal access')}\n"
                f"└─• 🟢 {smallcaps('Use')} /allpersonal {smallcaps('to enable this again')}\n\n"
                f"💡 {smallcaps('To give personal access to specific users')}:\n"
                f"   {smallcaps('Use')} /addpersonal <user_id>\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await processing_msg.edit_text(message)
            
        except Exception as e:
            logger.error(f"Removeallpersonal command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @admin_required
    async def personal_status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Check global personal access status"""
        try:
            global_enabled = db.get_global_personal_access()
            personal_users = db.get_personal_users()
            
            status_icon = "🟢 ENABLED" if global_enabled else "🔴 DISABLED"
            
            message = format_text(
                f"🌍━━━━━━━━━━━━━━━━━━━━━━━🌍\n"
                f"     {heading('PERSONAL ACCESS STATUS')}\n"
                f"🌍━━━━━━━━━━━━━━━━━━━━━━━🌍\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🌍 {smallcaps('GLOBAL SETTING')}: {smallcaps(status_icon)}\n"
                f"│ 👥 {smallcaps('USERS WITH ACCESS')}: {smallcaps(str(len(personal_users)))}\n"
                f"└─────────────────────────┘\n\n"
            )
            
            if global_enabled:
                message += format_text(
                    f"📝 {smallcaps('GLOBAL MODE ACTIVE')}:\n"
                    f"├─• ✅ {smallcaps('ALL existing users have personal access')}\n"
                    f"├─• ✅ {smallcaps('NEW users get auto personal access')}\n"
                    f"└─• {smallcaps('Use')} /removeallpersonal {smallcaps('to disable')}\n\n"
                )
            else:
                message += format_text(
                    f"📝 {smallcaps('MANUAL MODE ACTIVE')}:\n"
                    f"├─• ❌ {smallcaps('New users do NOT get auto access')}\n"
                    f"├─• {smallcaps('Use')} /addpersonal {smallcaps('to give access to specific users')}\n"
                    f"└─• {smallcaps('Use')} /allpersonal {smallcaps('to enable global mode')}\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Personal status command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Register all handlers
    application.add_handler(CommandHandler("approve", approve_command))
    application.add_handler(CommandHandler("disapprove", disapprove_command))
    application.add_handler(CommandHandler("users", users_command))
    application.add_handler(CommandHandler("stats", stats_command))
    application.add_handler(CommandHandler("blockedports", blocked_ports_command))
    application.add_handler(CommandHandler("addreseller", add_reseller_command))
    application.add_handler(CommandHandler("removereseller", remove_reseller_command))
    application.add_handler(CommandHandler("resellers", resellers_command))
    application.add_handler(CommandHandler("addbalance", addbalance_command))
    application.add_handler(CommandHandler("resellerbalance", resellerbalance_command))
    application.add_handler(CommandHandler("setresellerexpiry", setresellerexpiry_command))
    application.add_handler(CommandHandler("addpersonal", add_personal_user_command))
    application.add_handler(CommandHandler("removepersonal", remove_personal_user_command))
    application.add_handler(CommandHandler("personalusers", personal_users_command))
    application.add_handler(CommandHandler("addgroup", add_group_command))
    application.add_handler(CommandHandler("removegroup", remove_group_command))
    application.add_handler(CommandHandler("groups", groups_command))
    application.add_handler(CommandHandler("delkey", delkey_command))
    application.add_handler(CommandHandler("resettrial", resettrial_command))
    application.add_handler(CommandHandler("resetalltrial", resetalltrial_command))
    application.add_handler(CommandHandler("confirm_resetalltrial", confirm_resetalltrial_command))
    application.add_handler(CommandHandler("cancel_resetalltrial", cancel_resetalltrial_command))
    application.add_handler(CommandHandler("trialusers", trialusers_command))
    application.add_handler(CommandHandler("allpersonal", allpersonal_command))
    application.add_handler(CommandHandler("removeallpersonal", removeallpersonal_command))
    application.add_handler(CommandHandler("personalstatus", personal_status_command))