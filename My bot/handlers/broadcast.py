import asyncio
import logging
from telegram import Update
from telegram.ext import ContextTypes, CommandHandler

from utils.decorators import admin_required
from utils.fonts import heading, smallcaps, vip, format_text

logger = logging.getLogger(__name__)

def register_broadcast_handlers(application, db, config):
    """Register all broadcast commands"""
    
    @admin_required
    async def broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if not context.args:
                await update.message.reply_text(
                    format_text(
                        f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                        f"     {heading('BROADCAST COMMAND')}\n"
                        f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                        f"❌ {smallcaps('Usage')}: /broadcast <message>\n\n"
                        f"{smallcaps('Examples')}:\n"
                        f"├─🔹 /broadcast System maintenance at 2 AM\n"
                        f"├─🔹 /broadcast New features added!\n"
                        f"└─🔹 /broadcast Server will be down for 1 hour\n\n"
                        f"💡 {smallcaps('Tips')}:\n"
                        f"├─• {smallcaps('Use')} /broadcast_test {smallcaps('to test first')}\n"
                        f"├─• {smallcaps('Use')} /broadcast_status {smallcaps('to see history')}\n"
                        f"└─• {smallcaps('Message will be sent to ALL users')}\n\n"
                        f"⚠️ {smallcaps('Use responsibly!')}"
                    )
                )
                return
            
            message = ' '.join(context.args)
            
            confirm_msg = await update.message.reply_text(
                format_text(
                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                    f"     {heading('BROADCAST PREVIEW')}\n"
                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                    f"📝 {smallcaps('MESSAGE')}:\n"
                    f"┌─────────────────────────┐\n"
                    f"{message[:400]}\n"
                    f"└─────────────────────────┘\n\n"
                    f"⚠️ {smallcaps('This will be sent to ALL users!')}\n\n"
                    f"✅ {smallcaps('Send? Reply with')}:\n"
                    f"├─ /confirm_broadcast - YES\n"
                    f"└─ /cancel_broadcast - NO\n\n"
                    f"⏳ {smallcaps('You have 60 seconds to decide...')}"
                )
            )
            
            context.user_data['broadcast_message'] = message
            context.user_data['broadcast_chat_id'] = update.effective_chat.id
            context.user_data['broadcast_message_id'] = confirm_msg.message_id
            
            async def clear_broadcast_data():
                await asyncio.sleep(60)
                if 'broadcast_message' in context.user_data:
                    del context.user_data['broadcast_message']
                    await update.message.reply_text("⏰ Broadcast cancelled (timeout).")
            
            asyncio.create_task(clear_broadcast_data())
            
        except Exception as e:
            logger.error(f"Broadcast error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def confirm_broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if 'broadcast_message' not in context.user_data:
                await update.message.reply_text("❌ No pending broadcast found. Use /broadcast first.")
                return
            
            message = context.user_data['broadcast_message']
            
            processing_msg = await update.message.reply_text(
                format_text(
                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                    f"     {heading('SENDING BROADCAST')}\n"
                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                    f"🔄 {smallcaps('Fetching users...')}\n"
                    f"⏳ {smallcaps('Please wait...')}"
                )
            )
            
            all_users = db.get_all_users()
            total_users = len(all_users)
            
            if total_users == 0:
                await processing_msg.edit_text("❌ No users found to broadcast.")
                del context.user_data['broadcast_message']
                return
            
            from database import get_current_time
            admin_name = update.effective_user.first_name or update.effective_user.username
            current_time = get_current_time()
            
            broadcast_text = format_text(
                f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                f"     {heading('ANNOUNCEMENT')}\n"
                f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                f"{message}\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📅 {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"│ 👑 {smallcaps('From: Admin')}\n"
                f"└─────────────────────────┘\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            success_count = 0
            fail_count = 0
            failed_users = []
            
            await processing_msg.edit_text(
                format_text(
                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                    f"     {heading('BROADCAST IN PROGRESS')}\n"
                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                    f"👥 {smallcaps('Total Users')}: {smallcaps(str(total_users))}\n"
                    f"✅ {smallcaps('Sent')}: 0\n"
                    f"❌ {smallcaps('Failed')}: 0\n\n"
                    f"⏳ {smallcaps('Sending...')}"
                )
            )
            
            for idx, user in enumerate(all_users, 1):
                user_id = user.get('user_id')
                if user_id:
                    try:
                        await context.bot.send_message(
                            chat_id=user_id,
                            text=broadcast_text,
                            parse_mode=None
                        )
                        success_count += 1
                    except Exception as e:
                        fail_count += 1
                        failed_users.append(user_id)
                        logger.error(f"Failed to send broadcast to {user_id}: {e}")
                    
                    if idx % 10 == 0:
                        try:
                            await processing_msg.edit_text(
                                format_text(
                                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                                    f"     {heading('BROADCAST IN PROGRESS')}\n"
                                    f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                                    f"👥 {smallcaps('Total Users')}: {smallcaps(str(total_users))}\n"
                                    f"✅ {smallcaps('Sent')}: {smallcaps(str(success_count))}\n"
                                    f"❌ {smallcaps('Failed')}: {smallcaps(str(fail_count))}\n\n"
                                    f"📊 {smallcaps('Progress')}: {idx}/{total_users}\n"
                                    f"⏳ {smallcaps('Sending...')}"
                                )
                            )
                        except:
                            pass
                    
                    await asyncio.sleep(0.1)
            
            db.save_broadcast(message, update.effective_user.id, admin_name, success_count, fail_count)
            
            report = format_text(
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                f"     {heading('BROADCAST COMPLETED')}\n"
                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                f"┌─────────────────────────┐\n"
                f"│ 📝 {smallcaps('MESSAGE')}: {message[:50]}{'...' if len(message) > 50 else ''}\n"
                f"│ 👥 {smallcaps('TOTAL USERS')}: {smallcaps(str(total_users))}\n"
                f"│ ✅ {smallcaps('SUCCESSFUL')}: {smallcaps(str(success_count))}\n"
                f"│ ❌ {smallcaps('FAILED')}: {smallcaps(str(fail_count))}\n"
                f"│ 📊 {smallcaps('SUCCESS RATE')}: {smallcaps(f'{(success_count/total_users*100):.1f}%')}\n"
                f"└─────────────────────────┘\n"
            )
            
            if failed_users and len(failed_users) <= 10:
                report += f"\n❌ {smallcaps('Failed Users')}: {', '.join(map(str, failed_users))}\n"
            elif failed_users:
                report += f"\n❌ {smallcaps('Failed Users')}: {len(failed_users)} {smallcaps('users (check logs)')}\n"
            
            report += format_text(
                f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await processing_msg.edit_text(report)
            del context.user_data['broadcast_message']
            
        except Exception as e:
            logger.error(f"Confirm broadcast error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def cancel_broadcast_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if 'broadcast_message' in context.user_data:
                del context.user_data['broadcast_message']
                await update.message.reply_text("❌ Broadcast cancelled.")
            else:
                await update.message.reply_text("❌ No pending broadcast to cancel.")
        except Exception as e:
            logger.error(f"Cancel broadcast error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def broadcast_test_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            if not context.args:
                await update.message.reply_text("❌ Usage: /broadcast_test <message>")
                return
            
            message = ' '.join(context.args)
            
            from database import get_current_time
            test_message = format_text(
                f"🧪━━━━━━━━━━━━━━━━━━━━━━━🧪\n"
                f"     {heading('TEST BROADCAST')}\n"
                f"🧪━━━━━━━━━━━━━━━━━━━━━━━🧪\n\n"
                f"{message}\n\n"
                f"┌─────────────────────────┐\n"
                f"│ ✅ {smallcaps('This is a TEST message')}\n"
                f"│ 📅 {smallcaps(get_current_time().strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                f"└─────────────────────────┘\n\n"
                f"💡 {smallcaps('To send to all users, use')}:\n"
                f"├─ /broadcast {message}\n"
                f"└─ {smallcaps('Then')} /confirm_broadcast\n\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(test_message)
            
        except Exception as e:
            logger.error(f"Broadcast test error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @admin_required
    async def broadcast_status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            broadcasts = db.get_broadcast_history(limit=10)
            
            if not broadcasts:
                await update.message.reply_text(
                    format_text(
                        f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                        f"     {heading('BROADCAST HISTORY')}\n"
                        f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                        f"❌ {smallcaps('No broadcast history found.')}\n\n"
                        f"💡 {smallcaps('Use')} /broadcast {smallcaps('to send your first broadcast!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            message = format_text(
                f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n"
                f"     {heading('BROADCAST HISTORY')}\n"
                f"📢━━━━━━━━━━━━━━━━━━━━━━━📢\n\n"
                f"📊 {smallcaps('Last')} {len(broadcasts)} {smallcaps('broadcasts')}:\n\n"
            )
            
            for idx, broadcast in enumerate(broadcasts, 1):
                timestamp = broadcast.get('timestamp')
                time_str = timestamp.strftime('%Y-%m-%d %H:%M') if timestamp else 'Unknown'
                success = broadcast.get('success_count', 0)
                fail = broadcast.get('fail_count', 0)
                total = broadcast.get('total_recipients', 0)
                sent_by = broadcast.get('sent_by_name', broadcast.get('sent_by', 'Unknown'))
                msg_preview = broadcast.get('message', '')[:50]
                
                message += (
                    f"{idx}. 📅 {time_str}\n"
                    f"   👤 {smallcaps('By')}: {sent_by}\n"
                    f"   ✅ {smallcaps('Success')}: {success} | ❌ {smallcaps('Failed')}: {fail} | 👥 {smallcaps('Total')}: {total}\n"
                    f"   📝 \"{msg_preview}{'...' if len(broadcast.get('message', '')) > 50 else ''}\"\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 {smallcaps('Use')} /broadcast {smallcaps('to send new message!')}\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Broadcast status error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Register handlers
    application.add_handler(CommandHandler("broadcast", broadcast_command))
    application.add_handler(CommandHandler("confirm_broadcast", confirm_broadcast_command))
    application.add_handler(CommandHandler("cancel_broadcast", cancel_broadcast_command))
    application.add_handler(CommandHandler("broadcast_test", broadcast_test_command))
    application.add_handler(CommandHandler("broadcast_status", broadcast_status_command))