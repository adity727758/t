import logging
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler

from utils.decorators import admin_required, master_owner_required
from utils.fonts import heading, smallcaps, vip, format_text

logger = logging.getLogger(__name__)

def register_blockuser_handlers(application, db, config):
    """Register all user blocking commands"""
    
    @master_owner_required
    async def blockuser_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Block a user from using the bot"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                        f"     {heading('BLOCK USER')}\n"
                        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                        f"❌ {smallcaps('Usage')}: /blockuser <user_id> [reason]\n\n"
                        f"{smallcaps('Example')}: /blockuser 123456789 Spamming\n\n"
                        f"📝 {smallcaps('Details')}:\n"
                        f"├─• {smallcaps('Blocked user cannot use any command')}\n"
                        f"├─• {smallcaps('Cannot redeem keys')}\n"
                        f"├─• {smallcaps('Cannot attack')}\n"
                        f"└─• {smallcaps('Cannot access bot')}\n\n"
                        f"⚠️ {smallcaps('Only Master Owner can use this!')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            reason = ' '.join(context.args[1:]) if len(context.args) > 1 else "No reason provided"
            
            # Check if user is master owner
            if user_id == config.MASTER_OWNER_ID:
                await update.message.reply_text("❌ Cannot block the Master Owner!")
                return
            
            # Check if already blocked
            blocked_user = db.db.blocked_users.find_one({"user_id": user_id})
            if blocked_user:
                await update.message.reply_text(f"❌ User {user_id} is already blocked!")
                return
            
            from database import get_current_time
            current_time = get_current_time()
            
            # Get user info
            user = db.get_user(user_id)
            username = user.get('username', 'Unknown') if user else 'Unknown'
            
            # Add to blocked users collection
            db.db.blocked_users.insert_one({
                "user_id": user_id,
                "username": username,
                "blocked_by": update.effective_user.id,
                "blocked_by_name": update.effective_user.username or str(update.effective_user.id),
                "reason": reason,
                "blocked_at": current_time,
                "is_blocked": True
            })
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('USER BLOCKED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 🚫 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                f"│ 👤 {smallcaps('USERNAME')}: @{username}\n"
                f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                f"│ 🕐 {smallcaps('BLOCKED AT')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"│ 👑 {smallcaps('BLOCKED BY')}: {smallcaps('Master Owner')}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
            # Notify the blocked user
            try:
                await context.bot.send_message(
                    user_id,
                    format_text(
                        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                        f"     {heading('YOU ARE BLOCKED')}\n"
                        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ ⚠️ {smallcaps('You have been blocked')}\n"
                        f"│    {smallcaps('from using this bot!')}\n"
                        f"│\n"
                        f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                        f"│ 🕐 {smallcaps('DATE')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                        f"└─────────────────────────┘\n\n"
                        f"💡 {smallcaps('Contact admin if you think this is a mistake.')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            except Exception as e:
                logger.error(f"Failed to notify blocked user: {e}")
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID!")
        except Exception as e:
            logger.error(f"Blockuser error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @master_owner_required
    async def unblockuser_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Unblock a user"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text(
                    format_text(
                        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                        f"     {heading('UNBLOCK USER')}\n"
                        f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                        f"❌ {smallcaps('Usage')}: /unblockuser <user_id>\n\n"
                        f"{smallcaps('Example')}: /unblockuser 123456789\n\n"
                        f"⚠️ {smallcaps('Only Master Owner can use this!')}"
                    )
                )
                return
            
            user_id = int(context.args[0])
            
            # Check if user is blocked
            blocked_user = db.db.blocked_users.find_one({"user_id": user_id})
            if not blocked_user:
                await update.message.reply_text(f"❌ User {user_id} is not blocked!")
                return
            
            from database import get_current_time
            current_time = get_current_time()
            
            # Get username
            username = blocked_user.get('username', 'Unknown')
            reason = blocked_user.get('reason', 'Unknown')
            
            # Remove from blocked users
            db.db.blocked_users.delete_one({"user_id": user_id})
            
            message = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('USER UNBLOCKED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ✅ {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                f"│ 👤 {smallcaps('USERNAME')}: @{username}\n"
                f"│ 📝 {smallcaps('PREVIOUS REASON')}: {smallcaps(reason)}\n"
                f"│ 🕐 {smallcaps('UNBLOCKED AT')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
            # Notify the unblocked user
            try:
                await context.bot.send_message(
                    user_id,
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('YOU ARE UNBLOCKED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🎉 {smallcaps('You have been')}\n"
                        f"│    {smallcaps('unblocked!')}\n"
                        f"│\n"
                        f"│ {smallcaps('You can now use the bot')}\n"
                        f"│ {smallcaps('again.')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            except Exception as e:
                logger.error(f"Failed to notify unblocked user: {e}")
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID!")
        except Exception as e:
            logger.error(f"Unblockuser error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @master_owner_required
    async def blockedusers_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """List all blocked users"""
        try:
            blocked_users = list(db.db.blocked_users.find().sort("blocked_at", -1))
            
            if not blocked_users:
                await update.message.reply_text(
                    format_text(
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                        f"     {heading('NO BLOCKED USERS')}\n"
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                        f"{smallcaps('No users are currently blocked.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            from database import make_aware
            message = format_text(
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                f"     {heading('BLOCKED USERS LIST')}\n"
                f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                f"📊 {smallcaps('Total Blocked')}: {smallcaps(str(len(blocked_users)))}\n\n"
            )
            
            for idx, user in enumerate(blocked_users[:20], 1):
                user_id = user.get('user_id')
                username = user.get('username', 'Unknown')
                reason = user.get('reason', 'No reason')
                blocked_at = user.get('blocked_at')
                
                if blocked_at:
                    blocked_at = make_aware(blocked_at)
                    time_str = blocked_at.strftime('%Y-%m-%d %H:%M')
                else:
                    time_str = 'Unknown'
                
                message += (
                    f"{idx}. 🚫 @{username}\n"
                    f"   ├─🆔 {user_id}\n"
                    f"   ├─📝 {smallcaps('Reason')}: {smallcaps(reason[:50])}\n"
                    f"   └─🕐 {smallcaps('Blocked')}: {smallcaps(time_str)}\n\n"
                )
            
            if len(blocked_users) > 20:
                message += f"\n*{smallcaps('And')} {len(blocked_users) - 20} {smallcaps('more blocked users...')}*"
            
            message += format_text(
                f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 {smallcaps('Commands')}:\n"
                f"├─ /blockuser <id> [reason] - {smallcaps('Block user')}\n"
                f"└─ /unblockuser <id> - {smallcaps('Unblock user')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Blockedusers error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    @master_owner_required
    async def checkblocked_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Check if a user is blocked"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /checkblocked <user_id>")
                return
            
            user_id = int(context.args[0])
            
            blocked_user = db.db.blocked_users.find_one({"user_id": user_id})
            
            if blocked_user:
                from database import make_aware
                blocked_at = blocked_user.get('blocked_at')
                time_str = make_aware(blocked_at).strftime('%Y-%m-%d %H:%M:%S UTC') if blocked_at else 'Unknown'
                reason = blocked_user.get('reason', 'No reason')
                blocked_by = blocked_user.get('blocked_by_name', blocked_user.get('blocked_by', 'Unknown'))
                
                message = format_text(
                    f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n"
                    f"     {heading('USER BLOCKED STATUS')}\n"
                    f"🚫━━━━━━━━━━━━━━━━━━━━━━━🚫\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🆔 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                    f"│ 👤 {smallcaps('USERNAME')}: @{blocked_user.get('username', 'Unknown')}\n"
                    f"│ 🚫 {smallcaps('STATUS')}: {smallcaps('BLOCKED')}\n"
                    f"│ 📝 {smallcaps('REASON')}: {smallcaps(reason)}\n"
                    f"│ 🕐 {smallcaps('BLOCKED AT')}: {smallcaps(time_str)}\n"
                    f"│ 👑 {smallcaps('BLOCKED BY')}: @{blocked_by}\n"
                    f"└─────────────────────────┘\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            else:
                message = format_text(
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                    f"     {heading('USER BLOCKED STATUS')}\n"
                    f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                    f"┌─────────────────────────┐\n"
                    f"│ 🆔 {smallcaps('USER ID')}: {smallcaps(str(user_id))}\n"
                    f"│ ✅ {smallcaps('STATUS')}: {smallcaps('NOT BLOCKED')}\n"
                    f"└─────────────────────────┘\n\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                )
            
            await update.message.reply_text(message)
            
        except ValueError:
            await update.message.reply_text("❌ Invalid user ID!")
        except Exception as e:
            logger.error(f"Checkblocked error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Function to check if user is blocked (to be used in other handlers)
    def is_user_blocked(user_id: int, db) -> bool:
        """Check if a user is blocked (utility function)"""
        try:
            blocked = db.db.blocked_users.find_one({"user_id": user_id})
            return blocked is not None
        except Exception as e:
            logger.error(f"Error checking blocked user: {e}")
            return False
    
    # Register handlers
    application.add_handler(CommandHandler("blockuser", blockuser_command))
    application.add_handler(CommandHandler("unblockuser", unblockuser_command))
    application.add_handler(CommandHandler("blockedusers", blockedusers_command))
    application.add_handler(CommandHandler("checkblocked", checkblocked_command))