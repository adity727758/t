import asyncio
import os
import subprocess
import logging
from telegram import Update, Bot as TelegramBot
from telegram.ext import ContextTypes, CommandHandler

from utils.decorators import master_owner_required
from utils.fonts import heading, smallcaps, vip, format_text

logger = logging.getLogger(__name__)

# Store running bot processes
hosted_bot_processes = {}

async def run_hosted_bot(bot_token: str, owner_id: int, bot_name: str, api_url: str, api_key: str, config):
    """Run a hosted bot as a subprocess with its own SQLite database"""
    try:
        # Create unique database name for this bot
        db_name = f"hosted_bots/bot_{owner_id}_{bot_token[-10:]}.db"
        
        # Get the path to the hosted bot template
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        template_path = os.path.join(script_dir, "hosted_bot_template.py")
        
        if not os.path.exists(template_path):
            logger.error(f"Hosted bot template not found at {template_path}")
            return False
        
        # Create environment variables for the subprocess
        env = os.environ.copy()
        env["BOT_TOKEN"] = bot_token
        env["OWNER_ID"] = str(owner_id)
        env["DB_PATH"] = db_name
        env["API_URL"] = api_url
        env["API_KEY"] = api_key
        env["MAX_CONCURRENT_ATTACKS_PER_USER"] = str(config.MAX_CONCURRENT_ATTACKS_PER_USER)
        env["MAX_TOTAL_CONCURRENT_ATTACKS"] = str(config.MAX_TOTAL_CONCURRENT_ATTACKS)
        env["MAX_ATTACK_DURATION"] = str(config.MAX_ATTACK_DURATION)
        env["MIN_ATTACK_DURATION"] = str(config.MIN_ATTACK_DURATION)
        env["TRIAL_DURATION_HOURS"] = str(config.TRIAL_DURATION_HOURS)
        
        # Run the bot as a subprocess
        process = await asyncio.create_subprocess_exec(
            "python3", template_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env
        )
        
        hosted_bot_processes[bot_token] = {
            "process": process,
            "db_path": db_name,
            "owner_id": owner_id,
            "bot_name": bot_name
        }
        
        logger.info(f"Started hosted bot: {bot_name}")
        return True
    except Exception as e:
        logger.error(f"Error running hosted bot: {e}")
        return False

async def stop_hosted_bot(bot_token: str) -> bool:
    """Stop a hosted bot"""
    try:
        if bot_token in hosted_bot_processes:
            process_info = hosted_bot_processes[bot_token]
            process = process_info["process"]
            
            # Terminate the process
            process.terminate()
            await asyncio.sleep(2)
            if process.returncode is None:
                process.kill()
            
            del hosted_bot_processes[bot_token]
            logger.info(f"Stopped hosted bot: {bot_token}")
            return True
        return False
    except Exception as e:
        logger.error(f"Error stopping hosted bot: {e}")
        return False

def register_hosting_handlers(application, db, config, api_client):
    """Register all bot hosting commands (MASTER OWNER ONLY)"""
    
    @master_owner_required
    async def host_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Host another bot - MASTER OWNER ONLY"""
        try:
            user_id = update.effective_user.id
            username = update.effective_user.username
            
            if len(context.args) < 2:
                await update.message.reply_text(
                    format_text(
                        f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n"
                        f"     {heading('BOT HOSTING SYSTEM')}\n"
                        f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n\n"
                        f"❌ {smallcaps('Usage')}: /host <bot_token> <owner_id>\n\n"
                        f"{smallcaps('Example')}: /host 1234567890:ABCdefGHIjklMNO 987654321\n\n"
                        f"📝 {smallcaps('Details')}:\n"
                        f"├─• {smallcaps('Host another bot on this server')}\n"
                        f"├─• {smallcaps('Bot will run 24/7 automatically')}\n"
                        f"├─• {smallcaps('Owner can manage their hosted bot')}\n"
                        f"└─• {smallcaps('Use')} /myhosts {smallcaps('to see your hosted bots')}\n\n"
                        f"📋 {smallcaps('Commands')}:\n"
                        f"├─• /host [token] [owner_id] - {smallcaps('Host a bot')}\n"
                        f"├─• /myhosts - {smallcaps('View your hosted bots')}\n"
                        f"├─• /stopbot [token] - {smallcaps('Stop a hosted bot')}\n"
                        f"├─• /startbot [token] - {smallcaps('Start a hosted bot')}\n"
                        f"├─• /delbot [token] - {smallcaps('Delete hosted bot')}\n"
                        f"└─• /allhosts - {smallcaps('View all hosted bots')}\n\n"
                        f"⚠️ {smallcaps('Note: Owner ID is the Telegram user ID of the bot owner!')}\n"
                        f"⚠️ {smallcaps('MASTER OWNER ONLY COMMAND!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            bot_token = context.args[0]
            owner_id = int(context.args[1])
            bot_name = ' '.join(context.args[2:]) if len(context.args) > 2 else None
            
            # Verify bot token
            try:
                temp_bot = TelegramBot(token=bot_token)
                bot_info = await temp_bot.get_me()
                bot_name = bot_info.username or bot_name
            except Exception as e:
                await update.message.reply_text(
                    format_text(
                        f"❌ {smallcaps('Invalid bot token!')}\n\n"
                        f"{smallcaps('Error')}: {str(e)}\n\n"
                        f"{smallcaps('Please provide a valid bot token from @BotFather')}"
                    )
                )
                return
            
            processing_msg = await update.message.reply_text(
                format_text(
                    f"🔄 {smallcaps('Hosting bot')}: @{bot_name}\n"
                    f"👤 {smallcaps('Owner ID')}: {smallcaps(str(owner_id))}\n"
                    f"⏳ {smallcaps('Please wait...')}"
                )
            )
            
            # Check if bot is already hosted
            existing_bot = db.get_hosted_bot(bot_token)
            if existing_bot:
                await processing_msg.edit_text(
                    format_text(
                        f"❌ {smallcaps('Bot is already hosted!')}\n\n"
                        f"{smallcaps('Bot')}: @{existing_bot.get('bot_name', 'Unknown')}\n"
                        f"{smallcaps('Owner')}: {existing_bot.get('owner_id')}\n"
                        f"{smallcaps('Status')}: {existing_bot.get('status')}"
                    )
                )
                return
            
            # Add to database
            if db.add_hosted_bot(bot_token, owner_id, username, bot_name):
                # Start the bot
                success = await run_hosted_bot(bot_token, owner_id, bot_name, api_client.api_url, api_client.api_key, config)
                
                if success:
                    from database import get_current_time
                    current_time = get_current_time()
                    
                    message = format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('BOT HOSTED SUCCESSFULLY')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"┌─────────────────────────┐\n"
                        f"│ 🤖 {smallcaps('BOT')}: @{bot_name}\n"
                        f"│ 🔑 {smallcaps('TOKEN')}: `{bot_token[:20]}...`\n"
                        f"│ 👤 {smallcaps('OWNER ID')}: {smallcaps(str(owner_id))}\n"
                        f"│ 🕐 {smallcaps('HOSTED AT')}: {smallcaps(current_time.strftime('%Y-%m-%d %H:%M:%S UTC'))}\n"
                        f"│ ✅ {smallcaps('STATUS')}: {smallcaps('RUNNING 24/7')}\n"
                        f"└─────────────────────────┘\n\n"
                        f"📋 {smallcaps('OWNER COMMANDS')}:\n"
                        f"├─• /myhosts - {smallcaps('View your bots')}\n"
                        f"├─• /stopbot [token] - {smallcaps('Stop your bot')}\n"
                        f"├─• /startbot [token] - {smallcaps('Start your bot')}\n"
                        f"└─• /delbot [token] - {smallcaps('Delete your bot')}\n\n"
                        f"⚠️ {smallcaps('The bot is now running 24/7!')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                    await processing_msg.edit_text(message)
                    
                    # Notify the owner
                    try:
                        await context.bot.send_message(
                            owner_id,
                            format_text(
                                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                                f"     {heading('YOUR BOT IS HOSTED!')}\n"
                                f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                                f"🤖 {smallcaps('Bot')}: @{bot_name}\n"
                                f"🔑 {smallcaps('Token')}: `{bot_token[:20]}...`\n\n"
                                f"{smallcaps('Your bot is now running 24/7!')}\n"
                                f"{smallcaps('Use')} /myhosts {smallcaps('to manage your bot.')}\n\n"
                                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                            )
                        )
                    except:
                        pass
                else:
                    await processing_msg.edit_text("❌ Failed to start the bot. Please check the token and try again.")
            else:
                await processing_msg.edit_text("❌ Failed to host bot. Please try again.")
                
        except ValueError:
            await update.message.reply_text("❌ Invalid owner ID. Please enter a valid Telegram user ID.")
        except Exception as e:
            logger.error(f"Host command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @master_owner_required
    async def myhosts_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """View hosted bots - MASTER OWNER ONLY"""
        try:
            bots = db.get_hosted_bots()
            
            if not bots:
                await update.message.reply_text(
                    format_text(
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                        f"     {heading('NO HOSTED BOTS')}\n"
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                        f"{smallcaps('No hosted bots found.')}\n\n"
                        f"{smallcaps('Use')} /host {smallcaps('to host a bot!')}\n"
                        f"{smallcaps('Example')}: /host <bot_token> <owner_id>\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            message = format_text(
                f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n"
                f"     {heading('HOSTED BOTS LIST')}\n"
                f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n\n"
                f"📊 {smallcaps('Total')}: {smallcaps(str(len(bots)))}\n\n"
            )
            
            for idx, bot in enumerate(bots, 1):
                bot_name = bot.get('bot_name', 'Unknown')
                owner_id = bot.get('owner_id', 'N/A')
                is_running = bot.get('is_running', False)
                created_at = bot.get('created_at')
                time_str = created_at.strftime('%Y-%m-%d %H:%M') if created_at else 'Unknown'
                
                status_icon = "🟢" if is_running else "🔴"
                status_text = "Running" if is_running else "Stopped"
                
                message += (
                    f"{idx}. {status_icon} @{bot_name}\n"
                    f"   ├─👤 {smallcaps('Owner')}: {smallcaps(str(owner_id))}\n"
                    f"   ├─📊 {smallcaps('Status')}: {smallcaps(status_text)}\n"
                    f"   ├─📅 {smallcaps('Hosted')}: {smallcaps(time_str)}\n"
                    f"   └─🔑 {smallcaps('Token')}: `{bot['bot_token'][:20]}...`\n\n"
                )
            
            message += format_text(
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📋 {smallcaps('Commands')}:\n"
                f"├─ /stopbot [token] - {smallcaps('Stop bot')}\n"
                f"├─ /startbot [token] - {smallcaps('Start bot')}\n"
                f"└─ /delbot [token] - {smallcaps('Delete bot')}\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Myhosts command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @master_owner_required
    async def stopbot_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Stop a hosted bot - MASTER OWNER ONLY"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /stopbot <bot_token>")
                return
            
            bot_token = context.args[0]
            
            bot_data = db.get_hosted_bot(bot_token)
            if not bot_data:
                await update.message.reply_text("❌ Bot not found in hosting list.")
                return
            
            success = await stop_hosted_bot(bot_token)
            
            if success:
                db.update_hosted_bot_status(bot_token, "stopped", False)
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('BOT STOPPED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"🤖 {smallcaps('Bot')}: @{bot_data.get('bot_name', 'Unknown')}\n"
                        f"{smallcaps('Use')} /startbot {smallcaps('to start it again.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            else:
                await update.message.reply_text("❌ Failed to stop bot.")
                
        except Exception as e:
            logger.error(f"Stopbot command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @master_owner_required
    async def startbot_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Start a hosted bot - MASTER OWNER ONLY"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /startbot <bot_token>")
                return
            
            bot_token = context.args[0]
            
            bot_data = db.get_hosted_bot(bot_token)
            if not bot_data:
                await update.message.reply_text("❌ Bot not found in hosting list.")
                return
            
            success = await run_hosted_bot(bot_token, bot_data.get('owner_id'), bot_data.get('bot_name'), api_client.api_url, api_client.api_key, config)
            
            if success:
                db.update_hosted_bot_status(bot_token, "active", True)
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('BOT STARTED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"🤖 {smallcaps('Bot')}: @{bot_data.get('bot_name', 'Unknown')}\n"
                        f"{smallcaps('The bot is now running 24/7!')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            else:
                await update.message.reply_text("❌ Failed to start bot.")
                
        except Exception as e:
            logger.error(f"Startbot command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @master_owner_required
    async def delbot_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Delete a hosted bot - MASTER OWNER ONLY"""
        try:
            if len(context.args) < 1:
                await update.message.reply_text("❌ Usage: /delbot <bot_token>")
                return
            
            bot_token = context.args[0]
            
            bot_data = db.get_hosted_bot(bot_token)
            if not bot_data:
                await update.message.reply_text("❌ Bot not found in hosting list.")
                return
            
            # Stop the bot first
            await stop_hosted_bot(bot_token)
            
            # Remove from database
            if db.remove_hosted_bot(bot_token):
                await update.message.reply_text(
                    format_text(
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n"
                        f"     {heading('BOT DELETED')}\n"
                        f"✅━━━━━━━━━━━━━━━━━━━━━━━✅\n\n"
                        f"🤖 {smallcaps('Bot')}: @{bot_data.get('bot_name', 'Unknown')}\n"
                        f"{smallcaps('The bot has been removed from hosting.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
            else:
                await update.message.reply_text("❌ Failed to delete bot.")
                
        except Exception as e:
            logger.error(f"Delbot command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")

    @master_owner_required
    async def allhosts_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
        """View all hosted bots - MASTER OWNER ONLY"""
        try:
            bots = db.get_hosted_bots()
            
            if not bots:
                await update.message.reply_text(
                    format_text(
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n"
                        f"     {heading('NO HOSTED BOTS')}\n"
                        f"📭━━━━━━━━━━━━━━━━━━━━━━━📭\n\n"
                        f"{smallcaps('No hosted bots found.')}\n\n"
                        f"━━━━━━━━━━━━━━━━━━━━━━━\n"
                        f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
                    )
                )
                return
            
            running_count = sum(1 for b in bots if b.get('is_running', False))
            total_bots = len(bots)
            
            message = format_text(
                f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n"
                f"     {heading('ALL HOSTED BOTS')}\n"
                f"🤖━━━━━━━━━━━━━━━━━━━━━━━🤖\n\n"
                f"📊 {smallcaps('Statistics')}:\n"
                f"├─ {smallcaps('Total')}: {smallcaps(str(total_bots))}\n"
                f"├─ {smallcaps('Running')}: {smallcaps(str(running_count))}\n"
                f"└─ {smallcaps('Stopped')}: {smallcaps(str(total_bots - running_count))}\n\n"
            )
            
            for idx, bot in enumerate(bots[:20], 1):
                bot_name = bot.get('bot_name', 'Unknown')
                owner_id = bot.get('owner_id', 'N/A')
                is_running = bot.get('is_running', False)
                status_icon = "🟢" if is_running else "🔴"
                
                message += f"{idx}. {status_icon} @{bot_name} ({smallcaps('Owner')}: {owner_id})\n"
            
            if len(bots) > 20:
                message += f"\n*{smallcaps('And')} {len(bots) - 20} {smallcaps('more bots...')}*"
            
            message += format_text(
                f"\n━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"⚠️ {smallcaps('Powered by ALL IN ONE')}"
            )
            
            await update.message.reply_text(message)
            
        except Exception as e:
            logger.error(f"Allhosts command error: {e}")
            await update.message.reply_text(f"❌ Error: {str(e)}")
    
    # Register handlers
    application.add_handler(CommandHandler("host", host_command))
    application.add_handler(CommandHandler("myhosts", myhosts_command))
    application.add_handler(CommandHandler("stopbot", stopbot_command))
    application.add_handler(CommandHandler("startbot", startbot_command))
    application.add_handler(CommandHandler("delbot", delbot_command))
    application.add_handler(CommandHandler("allhosts", allhosts_command))